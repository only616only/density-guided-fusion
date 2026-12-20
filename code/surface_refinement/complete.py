"""Run the same scan-conditioned surface repair on all frozen single-view inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
from time import monotonic

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.spatial import cKDTree

from cloudio import fps, sha, write
import revolved_surface
import surface

SEEDS = (42, 43, 44, 45)
ADDED_COUNT = 32768
EVAL_COUNT = 16384
METRIC_TOL = 1.02
MAX_SUPPORTED_SHIFT = 0.08 * 128
ARCH_RADIUS = 1.5
RELEASE = Path(__file__).resolve().parents[2] / "18场景单视角验证_20261215"
DATA = RELEASE.parent / "点云质量优化_20261215"
ANCHOR = RELEASE.parent / "曲面补全验证_20261215" / "clouds"


def read_cloud(path):
    header, body = path.read_bytes().split(b"end_header\n", 1)
    if b"property double x" not in header or b"property uchar blue" not in header:
        raise ValueError(f"Unsupported PLY: {path}")
    rows = np.frombuffer(body, dtype=[("xyz", "<f8", 3), ("rgb", "u1", 3)])
    if len(rows) != int(header.split(b"element vertex ")[1].splitlines()[0]):
        raise ValueError(f"Incorrect count in {path}")
    return rows["xyz"].copy()


def inspect_inputs(path):
    with np.load(path, allow_pickle=False) as frozen:
        scan = frozen["obs"]
        hypotheses = [frozen[str(seed)] for seed in SEEDS]
        roles, indices = frozen["base_roles"], frozen["base_ids"]
        archive_scale = float(frozen["h"])
    if scan.ndim != 2 or scan.shape[1] != 3 or len(scan) < 32 or not np.isfinite(scan).all():
        raise ValueError(f"Invalid scan in {path}")
    for points in hypotheses:
        if points.shape != (163840, 3) or not np.isfinite(points).all():
            raise ValueError(f"Invalid hypothesis in {path}")
    if roles.shape != indices.shape or not len(roles) or not np.isin(roles, SEEDS).all():
        raise ValueError(f"Invalid frozen acceptance data in {path}")
    if np.any((indices < 0) | (indices >= len(hypotheses[0]))) or archive_scale <= 0:
        raise ValueError(f"Invalid acceptance indices or scale in {path}")
    accepted = np.empty((len(roles), 3))
    for seed, points in zip(SEEDS, hypotheses):
        mask = roles == seed
        accepted[mask] = points[indices[mask]]
    return scan, hypotheses, accepted, archive_scale


def load_archive(folder, scan, input_hash, filenames):
    meta = json.loads((folder / "record.json").read_text())
    if meta["input_sha256"] != input_hash:
        raise ValueError(f"Archive does not match frozen inputs: {folder}")
    for filename in filenames:
        if sha(folder / filename) != meta["sha256"][filename]:
            raise ValueError(f"Archive checksum mismatch: {folder / filename}")
    native = read_cloud(folder / "native.ply")
    if native.shape != (len(scan) + ADDED_COUNT, 3) or not np.isfinite(native).all():
        raise ValueError(f"Invalid archived native cloud: {folder}")
    np.testing.assert_array_equal(native[:len(scan)], scan)
    return native, meta


def statistics(sample, scan, scale):
    tree = cKDTree(sample)
    distances = tree.query(scan)[0]
    neighbors = tree.query(sample, k=18)[1]
    offsets = (sample[neighbors] - sample[:, None]) / scale
    axes = np.linalg.eigh(offsets.transpose(0, 2, 1) @ offsets)[1]
    tangent = offsets[:, 1:] @ axes[:, :, 1:]
    angles = np.sort(np.arctan2(tangent[:, :, 0], tangent[:, :, 1]), axis=1)
    sector = np.diff(np.c_[angles, angles[:, 0] + 2 * np.pi], axis=1).max(1)
    patches = offsets[:, :16] - offsets[:, :16].mean(1, keepdims=True)
    residuals = np.linalg.svd(patches, compute_uv=False)[:, -1] / 4.0
    return dict(ucd=float(1e4 * np.mean(distances ** 2)), uhd=float(1e2 * np.max(distances)),
                one_sided=float(np.mean(sector > 2.8)), rough_median_h=float(np.median(residuals)),
                rough_p95_h=float(np.quantile(residuals, 0.95)))


def corroborated_points(native, scan, hypotheses, scale):
    additions = native[len(scan):]
    far = additions[cKDTree(scan).query(additions)[0] > 2.0 * scale]
    distances = np.stack([cKDTree(x).query(far)[0] for x in hypotheses])
    return far[np.count_nonzero(distances < 1.5 * scale, axis=0) >= 2]


def assess(added, scan, scale, baseline, protected, archive_scale, corroborated, library):
    native = np.vstack((scan, added))
    if native.shape != (len(scan) + ADDED_COUNT, 3) or not np.isfinite(native).all():
        raise ValueError("Invalid completion output")
    indices = fps(native, EVAL_COUNT, library)
    sample = native[indices]
    if len(np.unique(sample, axis=0)) != EVAL_COUNT:
        raise ValueError("Duplicate evaluation samples")
    result = statistics(sample, scan, scale)
    tree = cKDTree(native)
    arch_dist = tree.query(protected)[0] / archive_scale
    support_dist = tree.query(corroborated)[0] / scale
    result["arch_max_h"] = float(arch_dist.max(initial=0.0))
    result["support_p95_h"] = float(np.quantile(support_dist, 0.95)) if len(support_dist) else 0.0
    failures = []
    if any(result[metric] > METRIC_TOL * baseline[metric] for metric in ("ucd", "uhd")):
        failures.append("scan distance exceeds 2% tolerance")
    if result["arch_max_h"] > ARCH_RADIUS:
        failures.append("loss of corroborated doubly attached structure")
    if result["support_p95_h"] > MAX_SUPPORTED_SHIFT:
        failures.append("displacement of corroborated earlier surface")
    continuity = result["one_sided"] < 0.95 * baseline["one_sided"]
    smoothness = (result["rough_median_h"] < 0.92 * baseline["rough_median_h"] and
                  result["one_sided"] <= 1.05 * baseline["one_sided"])
    if not ((continuity or smoothness) and result["rough_p95_h"] <= 1.02 * baseline["rough_p95_h"]):
        failures.append("no clear continuity or smoothness gain with controlled tail residual")
    return native, indices, dict(result, passed=not failures, rejected=failures)


def save_scene(folder, native, indices, scan_count, record):
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "native.ply", native, np.arange(len(native)) >= scan_count)
    write(folder / "eval16384.ply", native[indices], indices >= scan_count)
    np.savez(folder / "origin.npz", mixed_indices=indices, n_scan=scan_count)
    record.update(scan=scan_count, native=len(native), evaluation=EVAL_COUNT,
                  added_eval=int((indices >= scan_count).sum()),
                  sha256={name: sha(folder / name) for name in ("native.ply", "eval16384.ply", "origin.npz")})
    (folder / "record.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def process(source, previous, anchors, output, library, protocol):
    start = monotonic()
    scan, hypotheses, accepted, archive_scale = inspect_inputs(source)
    scale = float(np.linalg.norm(np.ptp(scan, axis=0)) / 128)
    if scale <= 0:
        raise ValueError(f"Invalid scan extent in {source}")
    digest = sha(source)
    prior, prior_record = load_archive(previous / source.stem, scan, digest,
                                      ("native.ply", "eval16384.ply", "origin.npz"))
    anchor, anchor_record = load_archive(anchors / source.stem, scan, digest, ("native.ply", "origin.npz"))
    with np.load(anchors / source.stem / "origin.npz", allow_pickle=False) as origin:
        mask = origin["native_arch"].astype(bool)
        np.testing.assert_equal(float(origin["h"]), archive_scale)
    if mask.shape != (len(anchor),) or mask[:len(scan)].any() or mask.sum() != anchor_record["arch_native"]:
        raise ValueError(f"Invalid archival structure mask for {source.stem}")
    protected = anchor[mask]
    prior_ids = fps(prior, EVAL_COUNT, library)
    np.testing.assert_array_equal(prior[prior_ids], read_cloud(previous / source.stem / "eval16384.ply"))
    with np.load(previous / source.stem / "origin.npz", allow_pickle=False) as origin:
        np.testing.assert_array_equal(origin["mixed_indices"], prior_ids)
    previous_quality = statistics(prior[prior_ids], scan, scale)
    support = corroborated_points(prior, scan, hypotheses, scale)
    score = partial(assess, scan=scan, scale=scale, baseline=previous_quality,
                    protected=protected, archive_scale=archive_scale, corroborated=support, library=library)

    fit, geometry = revolved_surface.try_fit(scan, hypotheses, accepted, 128 * scale)
    if fit is not None:
        proposal = revolved_surface.reconstruct(fit, scan, ADDED_COUNT)
        branch = "open_revolved_surface"
        model = dict(status="available" if proposal is not None else "insufficient ring samples")
    else:
        proposal, model = surface.reconstruct(scan, hypotheses, accepted, scale, ADDED_COUNT, library)
        branch = "exterior_surface"
    result = None if proposal is None else score(proposal)
    proposal_quality = None if result is None else result[2]
    local_quality = None
    if result is not None and result[2]["passed"]:
        native, indices = result[:2]
        chosen = branch
    else:
        additions = surface.refine(prior[len(scan):], scan, protected, scale)
        local, local_ids, local_quality = score(additions)
        if local_quality["passed"]:
            native, indices = local, local_ids
            chosen = "local_surface_refinement"
        else:
            native, indices = prior, prior_ids
            chosen = "retain_previous"
    np.testing.assert_array_equal(native[:len(scan)], scan)
    record = dict(key=source.stem, views=1, seeds=SEEDS, scale_h=scale, frozen_accepted_points=len(accepted),
                  input_sha256=digest, previous=prior_record["sha256"], anchor=anchor_record["sha256"],
                  protocol_sha256=protocol, candidate_branch=branch, applied_branch=chosen,
                  corroborated_points=len(support), protected_arch_points=len(protected),
                  geometry_test=geometry, surface=model, previous_quality=previous_quality,
                  candidate_quality=proposal_quality, local_quality=local_quality)
    save_scene(output / "clouds" / source.stem, native, indices, len(scan), record)
    print(f"{source.stem} {chosen} {monotonic() - start:.1f}s", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DATA / "inputs")
    parser.add_argument("--previous", type=Path, default=RELEASE / "final/clouds")
    parser.add_argument("--anchors", type=Path, default=ANCHOR)
    parser.add_argument("--fps", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", default=3, type=int)
    args = parser.parse_args()
    paths = sorted(args.inputs.glob("*.npz")) if args.inputs.is_dir() else [args.inputs]
    if not paths or not args.fps.is_file():
        raise FileNotFoundError("Expected frozen input NPZs and the compiled FPS library")
    args.out.mkdir(parents=True, exist_ok=False)
    code = Path(__file__).resolve().parent
    rules = dict(views=1, seeds=SEEDS, added=ADDED_COUNT, evaluation=EVAL_COUNT, scan_relative_limit=METRIC_TOL,
                 arch_radius_h=ARCH_RADIUS, corroborated_surface_p95_limit_h=MAX_SUPPORTED_SHIFT,
                 input_npz_sha256={path.stem: sha(path) for path in paths},
                 code_sha256={name: sha(code / name) for name in
                              ("complete.py", "surface.py", "revolved_surface.py", "cloudio.py", "exact_fps.cpp")},
                 fps_sha256=sha(args.fps))
    protocol = args.out / "protocol.json"
    protocol.write_text(json.dumps(rules, indent=2) + "\n")
    job = partial(process, previous=args.previous, anchors=args.anchors, output=args.out,
                  library=args.fps, protocol=sha(protocol))
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        scenes = list(executor.map(job, paths))
    (args.out / "decisions.json").write_text(json.dumps(scenes, indent=2, allow_nan=False) + "\n")
    print(f"COMPLETE {len(scenes)} scenes", flush=True)


if __name__ == "__main__":
    main()
