"""Independently score the stored results and the three archived baselines."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from cloudio import fps, sha
from local_metrics import component_stats, edges, masks, neighbor_stats
from shape_metrics import Evaluator, ply

RELEASE = Path(__file__).resolve().parents[2] / "18场景单视角验证_20261215"
METHODS = ("PoinTr", "GenPC", "ComPC", "Previous", "Ours")
DATASETS = ("Redwood", "Synthetic", "All")
DISTANCE = ("UCD_x10000", "UHD_x100")
KEY_METRICS = {
    "UCD_x10000": -1, "UHD_x100": -1, "missing_F1_pct": 1, "seam_coverage_pct": 1,
    "missing_largest_pct": -1, "seam_largest_pct": -1, "missing_plane_median_pctD": -1,
    "missing_plane_p95_pctD": -1, "missing_sparse_pct": -1, "all_16nn_median_pctD": -1,
    "all_16nn_p95_pctD": -1, "spacing95_pctD": -1,
}
TIE_TOL = 1e-10


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archive_checks(key, scan, folder, library, input_hash, protocol_hash=None):
    record = json.loads((folder / "record.json").read_text())
    assert record["input_sha256"] == input_hash
    if protocol_hash is not None:
        assert record["protocol_sha256"] == protocol_hash
    for name, digest in record["sha256"].items():
        assert sha(folder / name) == digest, (key, name)
    native = ply(folder / "native.ply")
    result = ply(folder / "eval16384.ply")
    assert native.shape == (len(scan) + 32768, 3)
    np.testing.assert_array_equal(native[:len(scan)], scan)
    indices = fps(native, 16384, library)
    with np.load(folder / "origin.npz", allow_pickle=False) as origin:
        assert int(origin["n_scan"]) == len(scan)
        np.testing.assert_array_equal(indices, origin["mixed_indices"])
    np.testing.assert_array_equal(native[indices], result)
    return result, record, int((indices >= len(scan)).sum())


def evaluate_scene(source, reference_dir, comparison_dir, release, run, library, protocol_hash):
    key = source["样本编号"]
    reference = reference_dir / (key + ".npz")
    reference_record = json.loads((reference_dir / "index.json").read_text())[key]
    assert sha(reference) == reference_record["reference_sha256"]
    input_hash = reference_record["frozen_sha256"]
    protocol = json.loads((run / "protocol.json").read_text())
    assert input_hash == protocol["input_npz_sha256"][key]
    with np.load(reference, allow_pickle=False) as truth, np.load(comparison_dir / (key + ".npz"), allow_pickle=False) as comparisons:
        scan, gt = truth["scan"], truth["gt"]
        np.testing.assert_array_equal(scan, comparisons["scan"])
        np.testing.assert_array_equal(gt, comparisons["gt"])
        np.testing.assert_array_equal(truth["ComPC"], comparisons["ComPC"])
        clouds = {method: comparisons[method] for method in METHODS[:3]}
    assert len(scan) == reference_record["scan_count"]
    prior = release / "final/clouds"
    clouds["Previous"], _, _ = archive_checks(key, scan, prior / key, library, input_hash)
    clouds["Ours"], record, generated = archive_checks(key, scan, run / "clouds" / key, library, input_hash, protocol_hash)
    assert int(record["added_eval"]) == generated
    ev = Evaluator(scan, gt)
    zones = masks(gt, scan, ev.tol)
    left, right, length = edges(gt, ev.tol)
    pairs = {}
    for edge_cap in (1.5, 1.2):
        mask = length <= edge_cap
        pairs[edge_cap] = csr_matrix(
            (np.ones(mask.sum(), dtype=np.uint8), (left[mask], right[mask])), shape=(len(gt), len(gt))
        )
    catalog = dict(key=key, dataset=source["数据集"], scene=source["场景"])
    rows, gaps = [], []
    largest_error = 0.0
    for method, points in clouds.items():
        assert points.shape == (16384, 3) and len(np.unique(points, axis=0)) == 16384
        tree = cKDTree(points)
        metric = ev.score(points)
        # Match the paper table of baselines and the previous Ours to stored full precision.
        if method != "Ours":
            prefix = "Ours" if method == "Previous" else method
            expected = [float(source[prefix + " UCD ×10000"]), float(source[prefix + " UHD ×100"])]
            actual = [metric["UCD"], metric["UHD"]]
            np.testing.assert_allclose(actual, expected, atol=TIE_TOL, rtol=0, err_msg=f"{key} {method}")
            largest_error = max(largest_error, *np.abs(np.asarray(actual) - expected))
        else:
            stats = (record["previous_quality"] if record["applied_branch"] == "retain_previous" else
                     record["local_quality"] if record["applied_branch"] == "local_surface_refinement" else
                     record["candidate_quality"])
            np.testing.assert_allclose([metric["UCD"], metric["UHD"]], [stats["ucd"], stats["uhd"]], atol=1e-12, rtol=0)
        far = points[ev.margin(points) > ev.tol]
        local = neighbor_stats(points, tree, far, ev.tol)
        ref_distance = tree.query(gt)[0] / ev.tol
        main = {}
        for edge_cap, graph in pairs.items():
            for threshold in (1.0, 1.25):
                values = {}
                for region, mask in zones.items():
                    missed = (ref_distance > threshold) & mask
                    n, pct, clustered, pieces = component_stats(graph, missed, mask.sum())
                    values.update({region + "_ref_n": int(mask.sum()), region + "_missed_pct": 100 * missed.sum() / mask.sum(),
                                   region + "_largest_n": n, region + "_largest_pct": pct,
                                   region + "_large_clusters_pct": clustered, region + "_components": pieces})
                gaps.append(dict(**catalog, method=method, threshold_pctD=threshold, edge_cap_pctD=edge_cap, **values))
                if edge_cap == 1.5 and threshold == 1.0:
                    main = values
        neighborhoods = points[tree.query(points, k=16)[1]]
        centered = neighborhoods - neighborhoods.mean(1, keepdims=True)
        plane = np.linalg.svd(centered, compute_uv=False)[:, -1] / 4.0 / ev.tol
        rows.append(dict(
            **catalog, method=method, n=len(points), UCD_x10000=metric["UCD"], UHD_x100=metric["UHD"],
            missing_F1_pct=metric["F1"], missing_recall_pct=metric["recall"], missing_precision_pct=metric["precision"],
            seam_coverage_pct=metric["seam"], coverage_pct=100 * np.mean(ref_distance <= 1.0),
            seam_largest_pct=main["seam_largest_pct"], missing_largest_pct=main["missing_largest_pct"],
            missing_plane_median_pctD=local["plane_rms_155"], missing_plane_p95_pctD=local["plane_p95_155"],
            missing_sparse_pct=local["sparse_pct_155"], spacing95_pctD=metric["spacing95"],
            all_16nn_median_pctD=np.median(plane), all_16nn_p95_pctD=np.quantile(plane, 0.95),
        ))
    branch = record["applied_branch"]
    print(f"{key} {branch}: UCD {rows[-1]['UCD_x10000']:.5f}  UHD {rows[-1]['UHD_x100']:.5f}  F1 {rows[-1]['missing_F1_pct']:.2f}", flush=True)
    return rows, gaps, dict(**catalog, scan_points=len(scan), added_points=32768,
                            evaluation_points=16384, from_scan=16384 - generated,
                            from_completion=generated, exact_input_prefix=True, recomputed_fps_equal=True,
                            distinct_eval_points=16384, method=branch, max_archived_distance_error=largest_error,
                            eval_sha256=record["sha256"]["eval16384.ply"])


def summarize(rows, audits, order):
    by_scene = {(row["key"], row["method"]): row for row in rows}
    metric_columns = list(rows[0])[5:]
    means, wins = [], []
    for dataset in DATASETS:
        keys = [key for key in order if dataset == "All" or by_scene[key, "Ours"]["dataset"] == dataset]
        for method in METHODS:
            means.append(dict(dataset=dataset, method=method, scenes=len(keys),
                              **{c: float(np.mean([by_scene[key, method][c] for key in keys])) for c in metric_columns}))
        for opponent in (*METHODS[:-1], "BestOfThree"):
            for metric, direction in KEY_METRICS.items():
                ours = np.array([by_scene[key, "Ours"][metric] for key in keys])
                others = METHODS[:3] if opponent == "BestOfThree" else (opponent,)
                best = direction * np.max([[direction * by_scene[key, m][metric] for key in keys] for m in others], axis=0)
                delta = direction * (ours - best)
                wins.append(dict(dataset=dataset, opponent=opponent, metric=metric, wins=int((delta > TIE_TOL).sum()),
                                 ties=int((abs(delta) <= TIE_TOL).sum()), losses=int((delta < -TIE_TOL).sum()),
                                 loss_scenes="|".join(key for key, v in zip(keys, delta) if v < -TIE_TOL)))
    short, changes = [], []
    decisions = {row["key"]: row["method"] for row in audits}
    for key in order:
        ours = by_scene[key, "Ours"]
        row = dict(dataset=ours["dataset"], scene=ours["scene"], key=key)
        short.append(dict(**row, **{f"{method} {metric}": by_scene[key, method][metric]
                                   for method in (*METHODS[:3], "Ours") for metric in DISTANCE}))
        changes.append(dict(**row, branch=decisions[key], **{
            name: value for metric in KEY_METRICS for name, value in
            ((f"Previous {metric}", by_scene[key, "Previous"][metric]),
             (f"Ours {metric}", ours[metric]), (f"Delta {metric}", ours[metric] - by_scene[key, "Previous"][metric]))
        }))
    joint = {}
    for method in (*METHODS[:-1], "BestOfThree"):
        opponents = METHODS[:3] if method == "BestOfThree" else (method,)
        def deltas(key):
            return [min(by_scene[key, baseline][metric] for baseline in opponents) - by_scene[key, "Ours"][metric]
                    for metric in DISTANCE]
        joint[method] = dict(
            strictly_lower=[key for key in order if min(deltas(key)) > TIE_TOL],
            no_higher=[key for key in order if min(deltas(key)) >= -TIE_TOL],
            at_least_one_higher=[key for key in order if min(deltas(key)) < -TIE_TOL],
        )
    return means, wins, short, changes, joint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=Path, required=True)
    parser.add_argument("--release", type=Path, default=RELEASE)
    parser.add_argument("--reference", type=Path, default=RELEASE.parent / "点云质量优化_20261215/reference")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with (args.release / "final/metrics/四方法_逐场景.csv").open(encoding="utf-8-sig") as file:
        table = [row for row in csv.DictReader(file) if row["样本编号"]]
    order = [row["样本编号"] for row in table]
    assert len(set(order)) == len(order) == 18
    assert {p.name for p in (args.run / "clouds").iterdir()} == set(order)
    assert sha(args.fps) == json.loads((args.run / "protocol.json").read_text())["fps_sha256"]
    job = partial(evaluate_scene, reference_dir=args.reference, comparison_dir=args.release / "comparators",
                  release=args.release, run=args.run, library=args.fps, protocol_hash=sha(args.run / "protocol.json"))
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(job, table))
    rows = [row for part, _, _ in results for row in part]
    gaps = [row for _, part, _ in results for row in part]
    audits = [audit for _, _, audit in results]
    assert len(rows) == 18 * 5 and len(gaps) == 18 * 5 * 4
    means, wins, short, changes, joint = summarize(rows, audits, order)
    for name, data in (("逐场景_全部指标", rows), ("逐场景_论文主表", short), ("逐场景_与上一版差值", changes),
                       ("几何缺口_阈值复核", gaps), ("数据集均值", means), ("逐项胜负", wins), ("文件与样本核对", audits)):
        write_csv(args.out / (name + ".csv"), data)
    summary = dict(scenes=18, method_rows=len(rows), reference_hashes_verified=18,
                   original_scan_coordinates_preserved=18, fps_reproduced=18, baseline_and_previous_rows_verified=72,
                   max_archived_distance_error=max(audit["max_archived_distance_error"] for audit in audits),
                   branch_counts={branch: sum(row["method"] == branch for row in audits)
                                  for branch in sorted({row["method"] for row in audits})},
                   joint_distance_comparison=joint, protocol_sha256=sha(args.run / "protocol.json"))
    (args.out / "校验记录.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("VERIFIED 18 scenes and 90 scored results", flush=True)


if __name__ == "__main__":
    main()
