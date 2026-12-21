"""Reconstruct a continuous exterior or refine a previously supported surface."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from cloudio import fps


def select_guide(scan, hypotheses):
    cells = np.floor(scan / 1.5).astype(np.int32)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inverse.reshape(-1)]
    weights = 0.5 * (weights / weights.sum() + 1.0 / len(scan))
    errors = []
    for candidate in hypotheses:
        distances = cKDTree(candidate).query(scan)[0]
        error = np.sqrt(weights @ np.minimum(distances, 6.0) ** 2)
        errors.append(float(error))
    return int(np.argmin(errors)), errors


def exterior(points, voxel, dilation, sigma, erosion):
    """Sample all three directions of the level surface after closing narrow gaps."""
    pad = 2 * dilation + 4 * sigma
    origin = points.min(0) - pad
    cells = np.rint((points - origin) / voxel).astype(np.int32)
    shape = cells.max(0) + int(pad / voxel) + 2
    field = np.zeros(shape, dtype=bool)
    field[tuple(cells.T)] = True
    expanded = ndimage.distance_transform_edt(~field) <= dilation / voxel
    filled = ndimage.binary_fill_holes(expanded)
    del field, expanded
    distance = ndimage.distance_transform_edt(filled).astype(np.float32)
    core = distance > erosion / voxel
    del filled, distance
    field = ndimage.gaussian_filter(core.astype(np.float32), sigma / voxel, mode="constant")
    samples = []
    for axis in range(3):
        grid = np.moveaxis(field, axis, 0)
        crossing = np.where((grid[1:] > 0.5) != (grid[:-1] > 0.5))
        xyz = np.stack(crossing, axis=1).astype(float)
        left = grid[crossing]
        right = grid[(crossing[0] + 1, *crossing[1:])]
        xyz[:, 0] += (0.5 - left) / (right - left)
        coordinates = np.argsort([axis, *(other for other in range(3) if other != axis)])
        samples.append(xyz[:, coordinates])
    return np.concatenate(samples) * voxel + origin


def spread_offsets(anchors, vertices, spacing, offsets, weights):
    lower = np.minimum(vertices.min(0), anchors.min(0)) - 4 * spacing
    upper = np.maximum(vertices.max(0), anchors.max(0))
    shape = np.ceil((upper - lower) / spacing).astype(int) + 4
    cells = np.rint((anchors - lower) / spacing).astype(int)
    flat = np.ravel_multi_index(cells.T, tuple(shape))
    positions = (vertices - lower) / spacing

    def interpolate(values):
        count = np.bincount(flat, weights=values, minlength=np.prod(shape)).reshape(shape)
        field = ndimage.gaussian_filter(count, 2.0, mode="constant")
        return ndimage.map_coordinates(field, positions.T, order=1)

    mass = interpolate(weights)
    displacement = np.stack([interpolate(weights * component) for component in offsets.T], axis=1)
    return displacement, mass


def align_surface(vertices, scan, accepted):
    """Use coarser then finer displacements, with the scan as the stronger constraint."""
    surface = vertices.copy()
    for size in (9.0, 7.0, 5.0, 4.0, 3.5, 3.0, 2.5, 2.0, 1.6):
        tree = cKDTree(surface)
        scan_distance, scan_ids = tree.query(scan)
        scan_roots = surface[scan_ids]
        scan_weight = np.exp(-0.5 * (scan_distance / min(size, 4.0)) ** 2)
        offsets, mass = spread_offsets(scan_roots, surface, size / 2, scan - scan_roots, scan_weight)
        accepted_distance, accepted_ids = tree.query(accepted)
        accepted_roots = surface[accepted_ids]
        accepted_weight = np.exp(-0.5 * (accepted_distance / min(1.65, 0.95 * size)) ** 2)
        extra, extra_mass = spread_offsets(
            accepted_roots, surface, size / 2, accepted - accepted_roots, accepted_weight
        )
        step = (offsets + 0.08 * extra) / (mass[:, None] + 0.08 * extra_mass[:, None] + 0.02)
        surface += 1.23 * step
    return surface


def distribute_on_surface(points, scan, budget, library):
    """Even out the generated samples in the tangent plane and smooth along the normal."""
    points = points[cKDTree(scan).query(points)[0] > 1.05]
    if len(points) < budget:
        return None, len(points)
    samples = points[fps(points, budget, library)]
    for _ in range(5):
        distances, indices = cKDTree(samples).query(samples, k=12)
        directions = samples[indices] - samples[:, None]
        weights = np.maximum(1.0 - distances / (1.36 * np.median(distances[:, 2])), 0.0)
        normals = np.linalg.eigh(directions.transpose(0, 2, 1) @ directions)[1][:, :, 0]
        repel = -0.68 * (weights[:, :, None] * directions).sum(1)
        tangent = repel - (repel * normals).sum(1)[:, None] * normals
        normal = 0.42 * (directions.mean(1) * normals).sum(1)[:, None] * normals
        samples += tangent + normal
    return samples, len(points)


def reconstruct(scan, hypotheses, accepted, scale, budget, library):
    # All inputs follow the same aligned y-up convention and use the same voxel axes.
    sine = np.sin(np.pi / 4)
    cosine = np.cos(np.pi / 4)
    axes = np.array([[cosine, 0, -sine], [0, 1, 0], [sine, 0, cosine]])
    observed = scan @ axes.T / scale
    candidates = [candidate @ axes.T / scale for candidate in hypotheses]
    support = accepted @ axes.T / scale
    guide, errors = select_guide(observed, candidates)
    surface = exterior(candidates[guide], voxel=0.49, dilation=2.4, sigma=1.5, erosion=2.65)
    if len(surface):
        surface = align_surface(surface, observed, support)
    samples, count = distribute_on_surface(surface, observed, budget, library)
    record = dict(guide_seed=42 + guide, guide_error_in_h=errors, eligible_level_samples=count)
    if samples is None:
        return None, dict(record, status="insufficient samples on the exterior surface")
    return (samples * scale) @ axes, dict(record, status="available")


def refine(added, scan, protected, scale):
    """Small normal displacements help where a new global surface is unsupported."""
    origin = added / scale
    scan = scan / scale
    locked = np.zeros(len(added), dtype=bool)
    if len(protected):
        locked = cKDTree(protected / scale).query(origin)[0] <= 0.9
    points = origin.copy()
    for _ in range(3):
        surface = np.vstack((points, scan))
        distances, indices = cKDTree(surface).query(points, k=20)
        weights = np.exp(-0.5 * (distances / 1.15) ** 2)
        weights /= weights.sum(1, keepdims=True)
        neighbors = surface[indices] - points[:, None]
        mean = (neighbors * weights[:, :, None]).sum(1)
        centered = neighbors - mean[:, None]
        values, axes = np.linalg.eigh(centered.transpose(0, 2, 1) @ (centered * weights[:, :, None]))
        normals = axes[:, :, 0]
        well_conditioned = (values[:, 1] > 0.08) & (values[:, 0] < 0.45 * values[:, 1])
        step = np.clip((mean * normals).sum(1) * 0.65, -0.30, 0.30)
        update = points + (well_conditioned * step)[:, None] * normals
        drift = update - origin
        limit = np.minimum(1.0, 0.60 / np.maximum(np.linalg.norm(drift, axis=1), 1e-12))
        points = origin + drift * limit[:, None]
        points[locked] = origin[locked]
    output = points * scale
    output[locked] = added[locked]
    return output
