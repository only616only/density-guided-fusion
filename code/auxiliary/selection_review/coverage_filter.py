"""Experimental two-pass filter for arrays from consensus_guided_fusion.py.

Call select_points(observation, candidates, fields) where fields is the frozen
gate_fields.npz produced with the default FusionConfig and the original GMMs.
Each output is a boolean mask over candidates, in their original order.
No reference ground truth, filenames or per-object parameters are used.
"""
import numpy as np
from scipy.spatial import cKDTree


def _extend(observation, candidates, selected, eligible, weight, radius):
    keep = selected.copy()
    occupied = np.vstack((observation, candidates[keep]))
    ids = np.flatnonzero(eligible & ~keep)
    if not ids.size:
        return keep
    distance = cKDTree(occupied).query(candidates[ids], distance_upper_bound=radius)[0]
    ids = ids[distance >= radius]
    if not ids.size:
        return keep
    ids = ids[np.argsort(-weight[ids], kind="stable")]
    points = candidates[ids]
    tree = cKDTree(points)
    excluded = np.zeros(len(points), dtype=bool)
    for i, index in enumerate(ids):
        if not excluded[i]:
            keep[index] = True
            excluded[tree.query_ball_point(points[i], radius)] = True
    return keep


def select_points(observation, candidates, fields):
    """Return (strong, supplemental) as disjoint masks. Keep the full input scan."""
    obs = np.ascontiguousarray(observation, dtype=np.float64)
    q = np.ascontiguousarray(candidates, dtype=np.float64)
    for x in (obs, q):
        if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected finite nonempty point arrays with three columns")
    log_ratio = fields["density_log_advantage"]
    mask = fields["observation_mask"]
    c = fields["consensus"]
    mean_support = fields["mean_support"]
    sigma = fields["sigma_q"]
    distance = fields["reference_distances"]
    if (any(x.shape != (len(q),) for x in (mask, log_ratio, c, mean_support, sigma))
            or distance.shape != (len(q), 3) or mask.dtype != np.bool_
            or not np.all(sigma > 0) or not np.isfinite(distance).all()):
        raise ValueError("Incompatible frozen fields")
    h = np.linalg.norm(np.ptp(np.vstack((obs, q)), axis=0)) / np.sqrt(16384)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Degenerate bounding box")
    pool = (log_ratio > 0) & ~mask
    core = pool & (c > 0) & (log_ratio + .25 * np.log(np.maximum(c, 1e-12)) > 0)
    if not np.array_equal(core, fields["accepted_mask"]):
        raise ValueError("Use source-aligned fields from the default consensus filter")
    extra = pool & ~core & (distance.min(axis=1) / sigma <= 2.0)
    strong = _extend(obs, q, np.zeros(len(q), dtype=bool), core, c, .8 * h)
    final = _extend(obs, q, strong, extra, mean_support, h)
    return strong, final & ~strong


def evaluate_cloud(observation, candidates, fields):
    """Return native cloud, 16,384 FPS indices, strong mask and supplemental mask."""
    from fpsample import fps_sampling
    strong, extra = select_points(observation, candidates, fields)
    native = np.vstack((observation, np.asarray(candidates)[strong | extra]))
    if len(native) < 16384:
        raise ValueError("Too few unique candidate slots for paper FPS")
    ids = fps_sampling(np.ascontiguousarray(native, dtype=np.float32), 16384, start_idx=0)
    return native, ids, strong, extra
