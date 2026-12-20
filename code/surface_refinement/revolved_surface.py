"""Fit a revolved open surface when the scan provides evidence of a wall and rim."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def axis_frame(axis):
    return Rotation.from_rotvec([axis[3], 0, -axis[2]]), np.array([axis[0], 0, axis[1]])


def orient(points, axis):
    rotation, center = axis_frame(axis)
    return rotation.inv().apply(points - center)


def wall_error(axis, points):
    x, height, z = orient(points, axis).T
    return np.hypot(x, z) - axis[4] - axis[5] * height


def try_fit(scan, hypotheses, accepted, diameter):
    """Coordinates have a canonical vertical axis from the single-view pipeline."""
    lower, upper = np.quantile(scan, [0.01, 0.99], axis=0)
    bounds = [np.quantile(cloud, [0.01, 0.99], axis=0).mean(0) for cloud in hypotheses]
    center = np.median(bounds, axis=0)
    center[1] = (lower[1] + upper[1]) * 0.5
    observed = (scan - center) / diameter
    height = observed[:, 1]
    a, b = np.quantile(height, [0.04, 0.60])
    wall = observed[(height > a) & (height < b)]
    lower_bounds = [-0.70, -0.70, -0.35, -0.35, 0.06, -0.25]
    upper_bounds = [0.70, 0.70, 0.35, 0.35, 0.65, 0.25]
    guess = [0, 0, 0, 0, np.clip(np.median(np.hypot(wall[:, 0], wall[:, 2])), 0.061, 0.649), 0]
    result = least_squares(
        wall_error, guess, bounds=(lower_bounds, upper_bounds), loss="soft_l1",
        f_scale=0.0009, args=(wall,), max_nfev=70,
    )
    axis = result.x
    radius = axis[4]
    residual = float(np.quantile(abs(wall_error(axis, wall)), 0.95) / radius)
    wall = orient(wall, axis)
    angle = np.angle(wall[:, 0] + 1j * wall[:, 2])
    front = float(np.angle(np.exp(1j * angle).mean()))
    deviations = np.abs(np.angle(np.exp(1j * (angle - front))))
    half_arc = float(np.quantile(deviations, 0.99))
    span = float(np.quantile(deviations, 0.9))
    xyz = orient(observed, axis)
    r, y = np.hypot(xyz[:, 0], xyz[:, 2]), xyz[:, 1]
    height_radius = float(np.diff(np.quantile(y, [0.01, 0.995])).item() / radius)
    diagnostic = dict(wall_residual_p95_over_radius=residual, half_arc_p90_rad=span, height_over_radius=height_radius)
    if not (result.success and residual <= 0.02 and 0.55 <= span <= 1.6 and 0.9 <= height_radius <= 4.0):
        return None, dict(diagnostic, status="scan does not support a tapered wall")

    near = (xyz[:, 0] * np.cos(front) + xyz[:, 2] * np.sin(front)) > 0.4 * r
    rim = near & (r > 1.05 * (radius + axis[5] * y)) & (y > np.median(y))
    diagnostic["observed_rim_points"] = int(rim.sum())
    if rim.sum() < max(32, 0.006 * len(observed)):
        return None, dict(diagnostic, status="observed rim is too sparse")
    shoulder, near_top = np.quantile(y[rim], [0.03, 0.995])
    width = near_top - shoulder
    rear_rim = ~near & (y > near_top - 0.2 * width) & (y < near_top + 0.3 * width)
    cap = (r < 0.5 * radius) & (y > near_top - 0.15 * radius)
    diagnostic.update(rim_width_over_radius=float(width / radius), rear_rim_points=int(rear_rim.sum()),
                      possible_cap_points=int(cap.sum()))
    if not (0.035 <= width / radius <= 0.38 and rear_rim.sum() >= 20 and cap.sum() < 0.005 * len(observed)):
        return None, dict(diagnostic, status="scan lacks an open rim profile")
    outer_rim = np.median(r[rim])
    opening = np.median(r[rear_rim])
    diagnostic["inner_to_outer_rim_radius"] = float(opening / outer_rim)
    if not 0.55 <= opening / outer_rim <= 0.95:
        return None, dict(diagnostic, status="no inward-facing rim evidence")

    support = [orient((x - center) / diameter, axis) for x in (*hypotheses, accepted)]
    foot_candidates = [p[np.hypot(p[:, 0], p[:, 2]) < 0.5 * radius, 1] for p in support[:4]]
    if min(map(len, foot_candidates)) < 24:
        return None, dict(diagnostic, status="insufficient base support from the four hypotheses")
    foot = np.median([np.quantile(y0, 0.05) for y0 in foot_candidates])
    circles, depths = [], []
    for index, cloud in enumerate(support):
        fit = fit_back_wall(cloud, axis, radius)
        circles.append(fit)
        if index == len(hypotheses):
            continue
        rr = np.linalg.norm(cloud[:, [0, 2]] - fit[:2], axis=1)
        floor = cloud[(rr < 0.32 * fit[2]) & (cloud[:, 1] > foot + 0.25 * radius), 1]
        depths.append(float(np.median(floor)) if len(floor) >= 24 else float("inf"))
    guide = int(np.argmin(depths))
    inner_base = depths[guide]
    if not foot < inner_base < shoulder - 0.45 * radius:
        return None, dict(diagnostic, status="hypotheses lack an interior below the rim")
    cloud, fit = support[guide], circles[guide]
    rr = np.linalg.norm(cloud[:, [0, 2]] - fit[:2], axis=1)
    inner_y = np.linspace(inner_base + 0.15 * radius, shoulder - 0.15 * radius, 6)
    samples = [
        rr[(abs(cloud[:, 1] - level) < 0.07 * radius) &
           (rr < fit[2] + fit[3] * cloud[:, 1] - 0.09 * radius) & (rr > 0.32 * radius)]
        for level in inner_y
    ]
    if min(map(len, samples)) < 12:
        return None, dict(diagnostic, status="interior wall support is too sparse")
    slope, offset = np.polyfit(inner_y, [np.median(v) for v in samples], 1)
    if not (0.12 * radius < offset + slope * inner_base < opening and 0 <= slope <= 0.65):
        return None, dict(diagnostic, status="interior profile is out of bounds")
    spec = dict(foot=float(foot), shoulder=float(shoulder), outer_rim=float(outer_rim), near_top=float(near_top),
                opening=float(opening), crown=float(np.quantile(y, 0.998)), inner_base=inner_base,
                inner_radius_offset=float(offset), inner_radius_slope=float(slope), front_angle=front,
                observed_half_arc=half_arc, guide_axes=np.array(circles), axis=axis, center=center, diameter=diameter)
    log = dict(diagnostic, status="open revolved surface", inner_guide_seed=42 + guide,
               inner_depth_over_radius=float((near_top - inner_base) / radius),
               axis=axis.tolist(), supported_candidates=len(hypotheses), gate_points=len(accepted))
    return spec, log


def fit_back_wall(points, axis, radius):
    body = points[np.abs(points[:, 1]) < 0.8 * radius]
    r = np.hypot(body[:, 0], body[:, 2])
    angle = np.clip((np.angle(body[:, 0] + 1j * body[:, 2]) + np.pi) / (2 * np.pi) * 64, 0, 63).astype(int)
    row = np.clip((body[:, 1] / radius + 0.8) / 1.6 * 8, 0, 7).astype(int)
    cell = angle + 64 * row
    order = np.lexsort((r, cell))
    _, start, count = np.unique(cell[order], return_index=True, return_counts=True)
    sample = body[order[start + (count * 0.68).astype(int)]]
    if len(sample) < 8:
        return np.array([0.0, 0.0, radius, axis[5]])

    def residual(p):
        return np.linalg.norm(sample[:, [0, 2]] - p[:2], axis=1) - p[2] - sample[:, 1] * p[3]

    return least_squares(residual, [0, 0, radius, axis[5]], loss="soft_l1", f_scale=0.0044).x


def meridian(spec):
    """Connect the supported exterior, rolled rim and interior without a lid."""
    base, shoulder, top = spec["foot"], spec["shoulder"], spec["near_top"]
    outer, opening = spec["outer_rim"], spec["opening"]
    width = top - shoulder
    axis = spec["axis"]

    def radius(y):
        return axis[4] + axis[5] * y

    foot = radius(base)
    exterior = np.array([
        [0, base], [foot - 0.25 * width, base], [foot - 0.10 * width, base + 0.04 * width],
        [foot - 0.02 * width, base + 0.12 * width], [radius(base + 0.25 * width), base + 0.25 * width],
        [radius(shoulder - 0.25 * width), shoulder - 0.25 * width],
        [radius(shoulder - 0.08 * width), shoulder - 0.08 * width],
        [radius(shoulder) + 0.05 * width, shoulder - 0.01 * width],
        [outer - 0.08 * width, shoulder], [outer - 0.02 * width, shoulder + 0.06 * width],
        [outer, shoulder + 0.15 * width], [outer, top - 0.23 * width], [outer - 0.035 * width, top - 0.10 * width],
        [outer - 0.15 * width, top + 0.01 * width], [opening + 0.23 * width, spec["crown"]],
        [opening + 0.10 * width, spec["crown"] - 0.03 * width],
        [opening, spec["crown"] - 0.16 * width], [opening - 0.14 * width, top - 0.15 * width],
    ])
    y = spec["inner_base"]
    offset, slope = spec["inner_radius_offset"], spec["inner_radius_slope"]
    upper = shoulder - 0.5 * width
    radius_at_base = offset + slope * y
    interior = np.array([
        [offset + slope * upper, upper], [radius_at_base + slope * width, y + width],
        [radius_at_base, y + 0.45 * width], [radius_at_base - 0.1 * width, y + 0.2 * width],
        [radius_at_base - 0.3 * width, y + 0.025 * width],
        [radius_at_base - 0.7 * width, y], [0, y],
    ])
    curve = np.vstack((exterior, interior))
    curve = np.vstack((curve[:5], np.linspace(curve[4], curve[5], 10)[1:-1], curve[5:]))
    return np.vstack((curve[:27], np.linspace(curve[26], curve[27], 10)[1:-1], curve[27:]))


def smoothstep(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def ring_points(spec, curve, count):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    s = np.linspace(0, arc[-1], 8192)
    profile = PchipInterpolator(arc, curve)(s)
    width = spec["near_top"] - spec["shoulder"]
    visibility = smoothstep((profile[:, 1] - spec["shoulder"]) / (2 * width) + 0.8)
    density = np.where((s > arc[1]) & (s < arc[24]), 1.0, 0.2 + 0.8 * visibility)
    segment = np.linalg.norm(np.diff(profile, axis=0), axis=1)
    distance = np.r_[0, np.cumsum(segment * np.sqrt(density[1:]))]
    area = np.r_[0, np.cumsum(segment * (profile[1:, 0] + profile[:-1, 0]) * np.pi * density[1:])]
    hexagonal_step = np.sqrt(3) / 2
    pitch = np.sqrt(area[-1] / count / hexagonal_step)
    rings = max(2, round(distance[-1] / (pitch * hexagonal_step)))
    levels = (np.arange(rings) + 0.5) * distance[-1] / rings
    radii, heights = [np.interp(levels, distance, x) for x in profile.T]
    points_per_ring = 2 * np.pi * radii * np.sqrt(np.interp(levels, distance, density)) / pitch
    for start in range(0, len(points_per_ring), 4):
        group = points_per_ring[start:start + 4]
        if np.ptp(group) < 0.1 * group.mean():
            group[:] = group.mean()
    points_per_ring = np.maximum(1, np.rint(points_per_ring)).astype(int)
    ring = np.repeat(np.arange(rings), points_per_ring)
    within = np.arange(points_per_ring.sum()) - np.repeat(np.r_[0, points_per_ring.cumsum()[:-1]], points_per_ring)
    phi = 2 * np.pi * (within + (ring % 2) * 0.5) / points_per_ring[ring]
    rr, yy = radii[ring], heights[ring]

    direction = np.abs(np.angle(np.exp(1j * (phi - spec["front_angle"]))))
    start = spec["observed_half_arc"]
    hidden = smoothstep((direction - start) / max(0.2, np.pi / 2 - start + 0.5))
    axis = spec["axis"]
    fitted = []
    for x, z, r, slope in spec["guide_axes"]:
        shift = x * np.cos(phi) + z * np.sin(phi)
        fitted.append(shift + np.sqrt(np.maximum((r + slope * yy) ** 2 + shift ** 2 - x ** 2 - z ** 2, 0)))
    radius = axis[4] + axis[5] * yy
    radius = np.maximum(radius, 0.05)
    outer = smoothstep((arc[21] - np.interp(levels, distance, s)[ring]) / (0.1 * axis[4]))
    wall = smoothstep((spec["crown"] - yy) / (0.6 * axis[4]))
    rr *= 1 + 0.4 * hidden * wall * outer * np.clip((np.median(fitted, axis=0) - radius) / radius, -0.35, 0.35)
    points = np.c_[rr * np.cos(phi), yy, rr * np.sin(phi)]
    rotation, axis_center = axis_frame(axis)
    return (rotation.apply(points) + axis_center) * spec["diameter"] + spec["center"]


def reconstruct(spec, scan, budget):
    curve = meridian(spec)
    count = round(budget * 45000 / 32768)
    scan_tree = cKDTree(scan)
    best = None
    for _ in range(10):
        points = ring_points(spec, curve, count)
        distances = scan_tree.query(points)[0]
        eligible = int(np.count_nonzero(distances > 0.0053 * spec["diameter"]))
        if len(points) >= budget and (best is None or abs(eligible - budget) < best[0]):
            best = (abs(eligible - budget), points, distances)
        if abs(eligible - budget) < 15 or eligible == 0:
            break
        count = round(count * np.clip(budget / eligible, 0.5, 2.0))
    if best is None:
        return None
    _, points, distances = best
    ids = np.sort(np.argpartition(distances, -budget)[-budget:])
    return points[ids]
