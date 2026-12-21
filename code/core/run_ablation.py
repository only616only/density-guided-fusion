"""Run the paper's point-selection controls and component ablation on 18 scenes."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import fmean, stdev
from tempfile import TemporaryDirectory

import numpy as np
from fpsample import fps_sampling
from scipy.spatial import cKDTree

from consensus_guided_fusion import read_scan, run_fusion, sha256, surface_spacing


ORIGINAL_ROOT = Path(os.environ.get("POINTCLOUD_COMPLETION_ROOT", Path.cwd())).expanduser().resolve()
GT_ROOT = Path("paper_artifacts/compc_official_synthetic_reproduced_10objects_v1/objects")


def configure_root(root):
    global ORIGINAL_ROOT, GT_ROOT
    ORIGINAL_ROOT = Path(root).expanduser().resolve()
    os.environ["POINTCLOUD_COMPLETION_ROOT"] = str(ORIGINAL_ROOT)
    GT_ROOT = Path("paper_artifacts/compc_official_synthetic_reproduced_10objects_v1/objects")
POINTS = 16384
SCAN_METRICS = ("UCD_x10000", "UHD_x100")
REGION_METRICS = ("precision_pct", "coverage_pct")
ACR_SEEDS = tuple(range(202610160, 202610165))
REGION_SEEDS = tuple(range(42, 47))
COMPONENTS = ("density_only", "with_mask", "with_consensus", "ours")
SCAN_VARIANTS = ("accept_all", "random_selection", *COMPONENTS)
REGION_VARIANTS = ("density_only", "with_mask", "with_consensus", "count_matched", "ours")


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def evaluate_scan(observation, additions):
    native = np.concatenate([observation, additions])
    if len(native) < POINTS:
        raise ValueError("The output has fewer than 16,384 points")
    indices = (np.arange(POINTS) if len(native) == POINTS else
               fps_sampling(np.ascontiguousarray(native, dtype=np.float32), POINTS, start_idx=0))
    distance = cKDTree(native[indices]).query(observation, workers=2)[0]
    return dict(UCD_x10000=float(np.mean(distance**2) * 1e4),
                UHD_x100=float(distance.max() * 1e2), accepted=len(additions)), indices


def evaluate_region(gt_path, observation, candidates, groups):
    gt = read_scan(gt_path)
    diagonal = float(np.linalg.norm(np.ptp(gt, axis=0)))
    tolerance = 0.01 * diagonal
    p95 = float(np.quantile(cKDTree(gt).query(observation, workers=2)[0], 0.95))
    sites = np.unique(observation, axis=0)
    spacing = surface_spacing(sites, 8)
    distance, nearest = cKDTree(sites).query(gt, workers=2)
    missing = gt[distance > np.maximum(3 * spacing[nearest], p95) + tolerance]
    if not len(missing):
        raise ValueError(f"No evaluable missing region in {gt_path}")
    hits = cKDTree(missing).query(candidates, workers=2)[0] <= tolerance

    def score(indices):
        coverage = cKDTree(candidates[indices]).query(missing, workers=2)[0] <= tolerance
        return dict(precision_pct=100 * float(hits[indices].mean()) if len(indices) else 0.0,
                    coverage_pct=100 * float(coverage.mean()), accepted=len(indices))

    scores = {name: score(np.flatnonzero(groups[name])) for name in COMPONENTS}
    density_indices = np.flatnonzero(groups["density_only"])
    count = scores["ours"]["accepted"]
    trials = [dict(seed=seed, **score(np.random.default_rng(seed).choice(
        density_indices, size=count, replace=False))) for seed in REGION_SEEDS]
    scores["count_matched"] = dict(accepted=count, **{
        metric: fmean(trial[metric] for trial in trials) for metric in REGION_METRICS
    })
    return dict(gt_file=str(gt_path), gt_sha256=sha256(gt_path), gt_points=len(gt),
                missing_points=len(missing), diagonal=diagonal, p95=p95, tolerance=tolerance,
                scores=scores, trials=trials)


def run_scene(project, output, record, ogre):
    key, scene, dataset = (record[name] for name in ("key", "scene_id", "dataset"))
    data_dir = "redwood" if dataset == "Redwood" else "plyobj"
    scan = project / f"data/upload/{data_dir}/indata/{scene}.ply"
    if sha256(scan) != record["input_sha256"]:
        raise ValueError(f"Original scan hash mismatch for {key}")

    if scene == "ogre":
        registration = Path(ogre["registration"])
        source = registration / "source.npz"
    else:
        registration = project / Path(record["output_path_original"]).relative_to(ORIGINAL_ROOT).parent
        source = registration / "registration_source/aligned.npz"
    observation = read_scan(scan)
    with np.load(source) as aligned:
        candidates = aligned["target_pcd_xyz"]

    with TemporaryDirectory(dir=output, prefix=f".{key}.") as temporary:
        stage = Path(temporary) / key
        full_dir = stage / "full"
        full = run_fusion(registration, scan, full_dir)
        if full["eval_count"] != POINTS:
            raise ValueError(f"Missing the 16,384-point evaluation output for {key}")
        with np.load(full_dir / "gate_fields.npz") as fields:
            density = fields["density_log_advantage"] > 0
            away_from_scan = ~fields["observation_mask"]
            consensus = fields["consensus_density_score"] > full["config"]["tau"]
            full_mask = fields["accepted_mask"]
            full_indices = fields["evaluation_indices"]
        with np.load(registration / "gate_fields.npz") as frozen:
            np.testing.assert_array_equal(density, frozen["mask"])
        np.testing.assert_array_equal(full_mask, away_from_scan & consensus)
        if np.any(full_mask & ~density):
            raise ValueError(f"Consensus selection is not a subset of density selection for {key}")

        groups = {
            "accept_all": np.ones(len(candidates), dtype=bool),
            "density_only": density,
            "with_mask": density & away_from_scan,
            "with_consensus": consensus,
            "ours": full_mask,
        }
        scores = {"ours": {metric: full[metric] for metric in SCAN_METRICS} |
                          {"accepted": full["accepted"]}}
        selections = {"ours_mask": full_mask, "ours_fps": full_indices}
        for name in ("accept_all", "density_only", "with_mask", "with_consensus"):
            keep = groups[name]
            scores[name], indices = evaluate_scan(observation, candidates[keep])
            selections[name + "_mask"] = keep
            selections[name + "_fps"] = indices

        trials = []
        for seed in ACR_SEEDS:
            keep = np.zeros(len(candidates), dtype=bool)
            keep[np.random.default_rng(seed).choice(len(keep), size=full["baseline_accepted"],
                                                   replace=False)] = True
            trial, indices = evaluate_scan(observation, candidates[keep])
            trials.append(dict(seed=seed, **trial))
            selections[f"random_{seed}_mask"] = keep
            selections[f"random_{seed}_fps"] = indices
        scores["random_selection"] = dict(accepted=full["baseline_accepted"], **{
            metric: fmean(trial[metric] for trial in trials) for metric in SCAN_METRICS
        })

        reference = record
        if scene == "ogre":
            reference = ogre["metrics"]
            saved = ogre["fusion_report"]
            for item in ("aligned_sha256", "baseline_gmm_sha256", "raw_scan_sha256",
                         "config", "baseline_accepted", "accepted"):
                if full[item] != saved[item]:
                    raise ValueError(f"Ogre checkpoint mismatch in {item}")
            np.testing.assert_allclose([full[metric] for metric in SCAN_METRICS],
                                       [float(reference["consensus_" + metric]) for metric in SCAN_METRICS],
                                       atol=1e-10, rtol=0)

        report = dict(key=key, scene=scene, dataset=dataset, registration=str(registration),
                      registration_origin="fresh_ogre" if scene == "ogre" else "paper_archive",
                      scan=str(scan), fusion=full, scores=scores, random_trials=trials,
                      density_metric_delta={
                          metric: scores["density_only"][metric] - float(reference[metric])
                          for metric in SCAN_METRICS
                      })
        if dataset == "Synthetic":
            report["missing_region"] = evaluate_region(
                project / GT_ROOT / scene / f"{scene}_GT.ply", observation, candidates, groups,
            )
        np.savez_compressed(stage / "selections.npz", **selections)
        write_json(stage / "report.json", report)
        stage.rename(output / key)
    return report


def write_results(output, reports, archive, ogre_run):
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ("key", "dataset", "variant", "accepted", *SCAN_METRICS))
        writer.writeheader()
        for report in reports:
            for name in SCAN_VARIANTS:
                writer.writerow(dict(key=report["key"], dataset=report["dataset"], variant=name,
                                     **report["scores"][name]))

    synthetic = [report for report in reports if report["dataset"] == "Synthetic"]
    with (output / "missing_region.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ("key", "variant", "missing_points", "accepted", *REGION_METRICS))
        writer.writeheader()
        for report in synthetic:
            region = report["missing_region"]
            for name in REGION_VARIANTS:
                writer.writerow(dict(key=report["key"], variant=name, missing_points=region["missing_points"],
                                     **region["scores"][name]))

    means = {}
    for dataset in ("Redwood", "Synthetic"):
        scenes = [report for report in reports if report["dataset"] == dataset]
        means[dataset] = dict(
            scenes=len(scenes),
            scores={name: {metric: fmean(report["scores"][name][metric] for report in scenes)
                           for metric in SCAN_METRICS} for name in SCAN_VARIANTS},
            random_seed_std={
                metric: stdev(fmean(report["random_trials"][i][metric] for report in scenes)
                              for i in range(len(ACR_SEEDS))) for metric in SCAN_METRICS
            },
        )
    region_means = {name: {metric: fmean(report["missing_region"]["scores"][name][metric]
                                       for report in synthetic) for metric in REGION_METRICS}
                    for name in REGION_VARIANTS}
    write_json(output / "summary.json", dict(
        state="CONSENSUS_ABLATION_PASSED", scenes=len(reports), eval_points=POINTS,
        config=reports[0]["fusion"]["config"], archive_sha256=sha256(archive),
        code_sha256={name: sha256(Path(__file__).with_name(name))
                     for name in ("run_ablation.py", "consensus_guided_fusion.py")},
        versions={name: version(name) for name in ("numpy", "scipy", "plyfile", "fpsample")},
        ogre_run=str(ogre_run), scan_random_seeds=ACR_SEEDS, region_random_seeds=REGION_SEEDS,
        scan_means=means, missing_region_scenes=len(synthetic), missing_region_means=region_means,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ORIGINAL_ROOT)
    parser.add_argument("--ogre-run", type=Path, required=True, help="Completed Ogre main experiment")
    parser.add_argument("--output", type=Path, required=True, help="New directory for ablation results")
    parser.add_argument("--workers", type=int, default=4, help="Parallel scene processes")
    args = parser.parse_args()
    configure_root(args.project)
    archive = args.project / "paper_results_materials/paper_results_18_objects/metrics_exact.json"
    data = read_json(archive)
    records = {record["key"]: record for record in data["records"] if record["method"] == "Ours"}
    keys = [scene["key"] for dataset in ("Redwood", "Synthetic") for scene in data["scene_order"][dataset]]
    if len(keys) != 18 or len(set(keys)) != 18 or set(keys) != records.keys():
        raise ValueError("The paper archive must contain the 18 expected scene records")

    status = read_json(args.ogre_run / "status.json")
    if status["state"] != "OURS_MAIN_COMPLETE":
        raise ValueError("Ogre generation and fusion must complete before component ablation")
    stages = args.ogre_run / "scenes/synthetic_ogre"
    build = args.ogre_run / read_json(stages / "build/done.json")["attempt"] / "output/ogre"
    fusion = args.ogre_run / read_json(stages / "consensus/done.json")["attempt"] / "fusion"
    with (args.ogre_run / "metrics.csv").open(newline="") as stream:
        ogre_metrics = next(row for row in csv.DictReader(stream) if row["key"] == "synthetic_ogre")
    ogre = dict(registration=str(build), metrics=ogre_metrics, fusion_report=read_json(fusion / "report.json"))
    args.output.mkdir(parents=True)
    scenes = args.output / "scenes"
    scenes.mkdir()
    reports = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(run_scene, args.project, scenes, records[key], ogre): key for key in keys}
        for future in as_completed(pending):
            key = pending[future]
            reports[key] = future.result()
            print(f"{len(reports)}/{len(keys)} {key} complete", flush=True)
    write_results(args.output, [reports[key] for key in keys], archive, args.ogre_run)
    print(f"CONSENSUS_ABLATION_PASSED {args.output}", flush=True)


if __name__ == "__main__":
    main()
