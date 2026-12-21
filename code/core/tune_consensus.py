"""Tune consensus fusion on frozen registrations with a registered reference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import ctypes
from dataclasses import asdict, replace
import hashlib
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np
from fpsample import fps_sampling
from scipy.spatial import cKDTree

import consensus_guided_fusion as fusion


ORIGINAL_ROOT = Path(os.environ.get("POINTCLOUD_COMPLETION_ROOT", Path.cwd())).expanduser().resolve()
PAPER = Path("paper_results_materials/paper_results_18_objects")
OUT_CHAIR = "out-chair"
SCENES = {
    "horse": (0.15967811908923493, 0.6652621899077377, 99654,
              "4a557cc97a2a86a3f1b80a2adb82cd6627ba29c529c00b4135129a02a8b09a82"),
    "max-planck": (0.2479053886695284, 0.812217307785951, 98588,
                   "7974089b7aabe09ace0757ce6d475dafd64be70685e2018ef4c2ad0315ad0f47"),
    "homer": (0.15931740985612255, 0.6643494427018655, 106423,
              "6ac59419910f1b9ef181148aec6854c4a79d5562acdaace3d62e2d6c64e5d793"),
    "stanford-bunny": (0.31158923910780295, 0.884858576085925, 105842,
                       "c518749c16293c2eff173bd62f082158fd53d171e1c1baf8104934b8339c7aa4"),
    "ogre": (0.19293662778654327, 0.7538867070581063, 125938,
             "624e3dcc6e92ca71283d15d311ecb04e56bc91a72d704fc022b97b8eb5a2a0c9"),
    OUT_CHAIR: (0.16777637047407384, 0.6660750102811623, 99121,
                "e655840b3b1d7807133fb15add240f21ea0a0214ca3c4d1329a59b20fb6ca88e"),
}
PARAMETERS = ("alpha", "beta", "k_max", "consensus_lambda", "gamma", "tau")
DEFAULT = fusion.FusionConfig()
EVAL_COUNT = 16384


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def record_scores(observed, prediction, missing, tolerance):
    tree = cKDTree(prediction)
    scan_distances = tree.query(observed)[0]
    missing_distances = tree.query(missing)[0]
    return dict(
        ucd=float(np.mean(scan_distances**2) * 1e4),
        uhd=float(scan_distances.max() * 1e2),
        fps_covered=int(np.count_nonzero(missing_distances <= tolerance)),
    )


def missing_region(observed, target):
    """Use the same geometric missing-region proxy as the three-scene check."""
    diagonal = float(np.linalg.norm(np.ptp(target, axis=0)))
    tolerance = 0.01 * diagonal
    sites = np.unique(observed, axis=0)
    spacing = fusion.surface_spacing(sites, 8)
    residual = float(np.quantile(cKDTree(target).query(observed)[0], .95))
    if not residual < tolerance:
        raise ValueError("The scan and GT disagree at the evaluation scale")
    distance, nearest = cKDTree(sites).query(target)
    missing = target[distance > np.maximum(3 * spacing[nearest], residual) + tolerance]
    if len(missing) == 0:
        raise ValueError("Empty missing-region proxy")
    return missing, tolerance


def ogre_checkpoints(run):
    status = json.loads((run / "status.json").read_text())
    if status["state"] != "OURS_MAIN_COMPLETE":
        raise ValueError(f"Ogre run is not complete: {run}")
    stages = run / "scenes/synthetic_ogre"
    build = json.loads((stages / "build/done.json").read_text())["attempt"]
    consensus = json.loads((stages / "consensus/done.json").read_text())["attempt"]
    return run / build / "output/ogre", run / consensus / "fusion"


def read_scene(root, scene, ogre_run=None):
    dataset, scene_id = ("Redwood", "05452") if scene == OUT_CHAIR else ("Synthetic", scene)
    data_type = "redwood" if dataset == "Redwood" else "plyobj"
    records = json.loads((root / PAPER / "metrics_exact.json").read_text())["records"]
    records = {row["method"]: row for row in records
               if row["dataset"] == dataset and row["scene_id"] == scene_id}
    old = records["Ours"]
    scan = root / "data/upload" / data_type / "indata" / f"{scene_id}.ply"
    if scene == "ogre":
        folder, checkpoint = ogre_checkpoints(ogre_run)
        gt = root / "paper_artifacts/compc_official_synthetic_reproduced_10objects_v1/objects/ogre/ogre_GT.ply"
        source = folder / "source.npz"
        paths = [folder / f"ref_{seed}.npz" for seed in fusion.REFERENCE_SEEDS]
        roles = ("source", *map(str, fusion.REFERENCE_SEEDS))
    else:
        checkpoint = None
        gt_dir = "data/upload/redwood/gtdata" if scene == OUT_CHAIR else "data/compc_synthetic/gtdata"
        gt = root / gt_dir / f"{scene_id}.ply"
        folder = root / Path(old["output_path_original"]).relative_to(ORIGINAL_ROOT).parent
        source = folder / "registration_source/aligned.npz"
        paths = [folder / f"registration_{seed}/aligned.npz" for seed in fusion.REFERENCE_SEEDS]
        roles = tuple(path.parent.name for path in (source, *paths))
    scan_sha = fusion.sha256(scan)
    gt_sha = fusion.sha256(gt)
    if scan_sha != old["input_sha256"] or gt_sha != SCENES[scene][3]:
        raise ValueError(f"Scan or GT hash mismatch for {scene}")
    alignments = {role: fusion.sha256(path) for role, path in zip(roles, (source, *paths), strict=True)}
    gmm_sha = fusion.sha256(folder / "spatial_models.npz")
    if checkpoint is not None:
        saved = json.loads((checkpoint / "report.json").read_text())
        if (saved["raw_scan_sha256"], saved["aligned_sha256"], saved["baseline_gmm_sha256"],
                saved["config"]) != (scan_sha, alignments, gmm_sha, asdict(DEFAULT)):
            raise ValueError("Ogre inputs do not match the completed main experiment")
    observed = fusion.read_scan(scan)
    with np.load(source) as data:
        registered = data["source_pcd_xyz"]
        candidate = fusion.xyz(data["target_pcd_xyz"], source)
    if registered.shape != observed.shape:
        raise ValueError("Raw scan does not match the registration")
    if not np.allclose(registered, observed, rtol=0, atol=1e-6):
        errors, nearest = cKDTree(registered).query(observed)
        if errors.max() > 1e-6 or len(np.unique(nearest)) != len(observed):
            raise ValueError("Raw scan does not match the registration")
    references = []
    for path in paths:
        with np.load(path) as data:
            np.testing.assert_allclose(data["source_pcd_xyz"], registered, rtol=0, atol=1e-6)
            references.append(fusion.xyz(data["target_pcd_xyz"], path))
    ratio = fusion.baseline_density(folder, candidate, references)
    candidate_tree = cKDTree(candidate)
    epsilon = float(np.median(candidate_tree.query(observed)[0]))
    spacing = fusion.surface_spacing(candidate, DEFAULT.surface_neighbors)
    fields = fusion.geometric_consensus(candidate, references, spacing, epsilon, DEFAULT)
    missing, tolerance = missing_region(observed, fusion.read_scan(gt))
    comparators = {}
    for label in ("PoinTr", "GenPC", "ComPC", "Ours"):
        record = records[label]
        path = root / PAPER / record["archive_path"]
        cloud = fusion.read_scan(path)
        if record["input_sha256"] != scan_sha or fusion.sha256(path) != record["output_sha256"]:
            raise ValueError(f"{scene} {label} input/output hash mismatch")
        if record.get("requires_fps_for_fixed_size_evaluation"):
            if len(cloud) != record["archived_point_count"] or len(cloud) <= EVAL_COUNT:
                raise ValueError(f"{path}: unexpected point count before FPS")
            indices = fps_sampling(np.ascontiguousarray(cloud, dtype=np.float32), EVAL_COUNT, start_idx=0)
            cloud = cloud[indices]
        if len(cloud) != EVAL_COUNT:
            raise ValueError(f"{path}: unexpected output point count")
        value = record_scores(observed, cloud, missing, tolerance)
        np.testing.assert_allclose([value["ucd"], value["uhd"]],
                                   [record["UCD_x10000"], record["UHD_x100"]],
                                   rtol=1e-10, atol=1e-10)
        comparators[label] = value
    return dict(scan=scan, folder=folder, observed=observed, candidate=candidate,
                candidate_tree=candidate_tree, ratio=ratio, epsilon=epsilon, spacing=spacing,
                mean=fields["mean_support"], spread=fields["support_std"],
                missing=missing, tolerance=tolerance, comparators=comparators, checkpoint=checkpoint,
                hashes=dict(scan_sha256=scan_sha, gt_sha256=gt_sha,
                            gmm_sha256=gmm_sha, alignments=alignments))


def parameter_grid(quick):
    geometries = [
        (.5, .5, 64), (1, 1, 64), (2, 1, 64), (1, 2, 64), (2, 2, 64),
        (1, 1, 128), (1, 2, 128), (2, 1, 128), (2, 2, 128), (3, 2, 128),
        (1, 2, 256), (2, 2, 256), (3, 2, 256), (4, 2, 256), (2, 4, 256),
        (4, 4, 256), (6, 3, 256), (4, 5, 384), (7, 4, 384),
    ]
    gates = [
        (1, .25, 0), (.5, .25, 0), (.7, .25, 0), (.85, .25, 0),
        (.5, .5, 0), (.7, .5, 0), (.85, .5, 0), (1, .5, 0),
        (.5, 1, 0), (.7, 1, 0), (.85, 1, 0), (1, 1, 0),
        (.5, .25, 2), (.7, .25, 2), (.85, .25, 2), (1, .25, 2),
        (.5, .25, 6), (.7, .25, 6), (.85, .25, 6), (1, .25, 6),
        (.5, .5, 12), (.7, .5, 12), (.85, .5, 12), (1, .5, 12),
        (.5, 1, 20), (.7, 1, 20), (.85, 1, 20),
        (.5, .25, -1), (1, .125, 0), (1.15, .25, 0), (1, 0, 0),
        (0, .5, 6), (.5, 2, 6), (.7, 2, 12), (.5, 1, 30),
    ]
    if quick:
        geometries = [(1, 1, 64), (2, 2, 128), (3, 2, 256), (4, 4, 256)]
        gates = [(1, .25, 0), (.5, .25, 0), (.7, .5, 0), (.85, .25, 6),
                 (.5, .5, 12), (.5, 1, 20)]
    return [replace(DEFAULT, **dict(zip(PARAMETERS, (*mask, *gate), strict=True)))
            for mask in geometries for gate in gates]


def wide_grid():
    geometries = [
        (0, 0, 64), (1, 1, 64), (0, 4, 192), (2, 4, 320), (4, 3, 320),
        (3, 5, 384), (4, 5, 512), (5, 6, 512), (6, 6, 512), (6, 3, 512),
        (7, 4, 512), (8, 2, 512), (8, 4, 640), (9, 5, 640), (11, 3, 768),
        (3, 8, 640), (1, 9, 640), (8, 8, 768),
    ]
    strengths = (.45, .75, .95, 1.05, 1.15)
    gamma_tau = [(.05, -1), (.0625, 6), (.125, 12), (.25, 20), (.5, 24), (1, 12),
                 (1, 24), (1.5, 12), (2, 0), (2, 16), (3, 6), (3, 12)]
    for (alpha, beta, k_max), strength, (gamma, tau) in product(geometries, strengths, gamma_tau):
        yield replace(DEFAULT, alpha=alpha, beta=beta, k_max=k_max,
                      consensus_lambda=strength, gamma=gamma, tau=tau)


def out_chair_gate_grid(prior):
    geometries = dict.fromkeys(
        (config.alpha, config.beta, config.k_max) for config in parameter_grid(False)
    )
    geometries.update(dict.fromkeys([
        (0, 4, 192), (1, 4, 384), (2, 3, 256), (2, 4, 288), (4, 3, 448),
        (3, 5, 384), (4, 5, 512), (5, 6, 512), (6, 3, 512), (3, 8, 640),
        (prior.alpha, prior.beta, prior.k_max),
    ]))
    strengths = (0, .25, .45, .65, .75, .85, .95, 1.05, 1.15)
    weights = (.015625, .0625, .25, 1, 4, 16, 64, 256)
    for (alpha, beta, k_max), strength, gamma in product(geometries, strengths, weights):
        yield replace(DEFAULT, alpha=alpha, beta=beta, k_max=k_max,
                      consensus_lambda=strength, gamma=gamma)


def refine(seeds):
    for config in seeds:
        for name, choices in (
            ("alpha", (config.alpha - .5, config.alpha + .5)),
            ("beta", (config.beta - .5, config.beta + .5)),
            ("k_max", (min(384, config.k_max + 64), max(32, config.k_max - 32))),
            ("consensus_lambda", (config.consensus_lambda - .075, config.consensus_lambda + .075)),
            ("gamma", (config.gamma / 2, config.gamma * 1.5)),
            ("tau", (config.tau - 1, config.tau + 1, config.tau + 3)),
        ):
            for value in choices:
                if value >= 0 or name == "tau":
                    yield replace(config, **{name: round(value, 6)})


def read_previous_best(batch, scene):
    previous = json.loads((batch / scene / "best_config.json").read_text())
    return fusion.FusionConfig(**previous)


def nearby_geometries(config, step):
    offsets = (-2 * step, -step, 0, step, 2 * step)
    for a, b in product(offsets, repeat=2):
        yield replace(config, alpha=max(0, config.alpha + a), beta=max(0, config.beta + b))
    for maximum in sorted({max(32, config.k_max + k) for k in (-64, -32, -16, 16, 32, 64, 128)}):
        for a, b in ((0, 0), (step, 0), (0, step), (-step, step), (step, -step)):
            yield replace(config, alpha=max(0, config.alpha + a),
                          beta=max(0, config.beta + b), k_max=maximum)


def nearby_gates(config):
    lambdas = sorted({max(0, round(config.consensus_lambda + d, 6))
                      for d in (-.1, -.05, -.025, 0, .025, .05, .1)})
    gammas = sorted({config.gamma * scale for scale in (.25, .5, 1, 1.5, 2)})
    thresholds = [config.tau + d for d in (-2, -1, -.5, 0, .5, 1, 2)]
    for strength, gamma, cutoff in product(lambdas, gammas, thresholds):
        yield replace(config, consensus_lambda=strength, gamma=gamma, tau=cutoff)


def sampler(library):
    if library:
        binary = ctypes.CDLL(str(library))
        float_array = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")
        index_array = np.ctypeslib.ndpointer(dtype=np.uintp, ndim=1, flags="C_CONTIGUOUS")
        binary.fps3.argtypes = [float_array, ctypes.c_size_t, ctypes.c_size_t, index_array]
        binary.fps3.restype = ctypes.c_int

        def accelerated(points):
            indices = np.empty(EVAL_COUNT, dtype=np.uintp)
            if binary.fps3(points, len(points), EVAL_COUNT, indices) != 0:
                raise RuntimeError("Exact FPS accelerator failed")
            return indices

        return accelerated
    return lambda points: fps_sampling(points, EVAL_COUNT, start_idx=0)


def tune_scene(root, scene, work, quick, library, previous=None, ogre_run=None):
    started = time.monotonic()
    out = work / scene
    out.mkdir()
    data = read_scene(root, scene, ogre_run)
    observed = data["observed"]
    candidate = data["candidate"]
    missing = data["missing"]
    limit = data["tolerance"]
    print(scene, "verified frozen inputs", flush=True)

    # Cache the exact candidate-to-GT match relation for the pre-FPS coverage.
    matches = data["candidate_tree"].query_ball_point(missing, limit)
    counts = np.fromiter(map(len, matches), dtype=np.int64)
    offsets = np.r_[0, counts.cumsum()[:-1]][counts > 0]
    match_ids = np.concatenate(matches[counts > 0]).astype(np.int32)
    correct_candidate = np.zeros(len(candidate), dtype=bool)
    correct_candidate[match_ids] = True
    del matches

    sample = sampler(library)
    geometry_cache = {}
    log_score_cache = {}
    mask_results = {}
    results = {}
    default_native_covered = 0

    def selection_fields(config):
        geometry = (config.alpha, config.beta, config.k_max)
        if geometry not in geometry_cache:
            geometry_cache[geometry] = fusion.adaptive_observation_mask(
                observed, data["candidate_tree"], data["spacing"], data["epsilon"], config
            )["observation_mask"]
        scoring = (config.consensus_lambda, config.gamma)
        if scoring not in log_score_cache:
            support = np.maximum(0, data["mean"] - config.consensus_lambda * data["spread"])
            log_score_cache[scoring] = fusion.density_gate(
                np.zeros(len(candidate), dtype=bool), data["ratio"], support, config
            )[0]
        return ~geometry_cache[geometry], log_score_cache[scoring]

    def selected(config):
        outside, score = selection_fields(config)
        return outside & (score > config.tau)

    def measure(config):
        accepted = selected(config)
        digest = hashlib.sha256(np.packbits(accepted).tobytes()).hexdigest()
        if digest not in mask_results:
            covered = int(np.count_nonzero(np.logical_or.reduceat(accepted[match_ids], offsets)))
            n_added = int(accepted.sum())
            n_hit = int(np.count_nonzero(accepted & correct_candidate))
            row = dict(accepted=n_added, native_hit=n_hit, native_covered=covered, mask_sha256=digest)
            if covered >= default_native_covered and len(observed) + n_added >= EVAL_COUNT:
                points = np.concatenate([observed, candidate[accepted]])
                f32 = np.ascontiguousarray(points, dtype=np.float32)
                indices = np.arange(EVAL_COUNT) if len(points) == EVAL_COUNT else sample(f32)
                if config == DEFAULT and library:
                    np.testing.assert_array_equal(indices, fps_sampling(f32, EVAL_COUNT, start_idx=0))
                row.update(record_scores(observed, points[indices], missing, limit))
                row["indices_sha256"] = hashlib.sha256(indices.astype("<i4").tobytes()).hexdigest()
            mask_results[digest] = row
        return mask_results[digest]

    default = measure(DEFAULT)
    np.testing.assert_allclose([default["ucd"], default["uhd"]], SCENES[scene][:2],
                               rtol=1e-10, atol=1e-10)
    if default["accepted"] != SCENES[scene][2]:
        raise ValueError(f"Default accepted-point count changed: {default}")
    if data["checkpoint"] is not None:
        with np.load(data["checkpoint"] / "gate_fields.npz") as fields:
            mask_hash = hashlib.sha256(np.packbits(fields["accepted_mask"]).tobytes()).hexdigest()
            fps_hash = hashlib.sha256(fields["evaluation_indices"].astype("<i4").tobytes()).hexdigest()
        if (default["mask_sha256"], default["indices_sha256"]) != (mask_hash, fps_hash):
            raise ValueError("Default Ogre mask or FPS indices do not match the main experiment")
    default_native_covered = default["native_covered"]
    original = data["ratio"] > 0
    original_native = int(np.count_nonzero(np.logical_or.reduceat(original[match_ids], offsets)))
    source_bound = len(offsets)
    results[DEFAULT] = default
    print(scene, "verified default UCD/UHD", default["ucd"], default["uhd"], flush=True)

    def search(configs, phase):
        for config in configs:
            if config in results:
                continue
            results[config] = measure(config)
            if len(results) % 40 == 0:
                evaluated = sum("ucd" in row for row in mask_results.values())
                print(scene, phase, len(results), "configs,", evaluated, "distinct FPS evaluations", flush=True)

    def satisfies(row):
        return ("ucd" in row and row["uhd"] <= default["uhd"] + 1e-12
                and row["fps_covered"] >= default["fps_covered"])

    def ranked():
        return sorted(((config, row) for config, row in results.items()
                       if config.gamma > 0 and satisfies(row)),
                      key=lambda item: (item[1]["ucd"], item[1]["uhd"],
                                        -item[1]["fps_covered"], -item[1]["native_covered"]))

    def top_for_geometry(limit):
        distinct = {}
        for config, _ in ranked():
            distinct.setdefault((config.alpha, config.beta, config.k_max), config)
        return list(distinct.values())[:limit]

    def coverage_thresholds(configs, quantiles=tuple(np.linspace(0, 1, 17)), score_floor=-1):
        for config in configs:
            outside, score = selection_fields(config)
            match_scores = np.where(outside[match_ids], score[match_ids], -np.inf)
            closest = np.maximum.reduceat(match_scores, offsets)
            if not default_native_covered:
                continue
            rank = len(closest) - default_native_covered
            upper = float(np.partition(closest, rank)[rank])
            if not np.isfinite(upper) or upper < score_floor:
                continue
            # A strict gate at the critical score would discard the boundary match.
            cutoff = np.nextafter(upper, -np.inf)
            thresholds = [cutoff]
            if quantiles:
                available = score[outside & np.isfinite(score) & (score >= score_floor) & (score <= upper)]
                thresholds = np.unique(np.r_[np.quantile(available, quantiles), cutoff])
            for tau in thresholds:
                yield replace(config, tau=float(min(tau, cutoff)))

    if previous:
        prior_best = read_previous_best(previous, scene)
        search([prior_best], "prior")
        if not satisfies(results[prior_best]):
            raise ValueError("Previously reported winner could not be reproduced")
        if scene == OUT_CHAIR:
            search(coverage_thresholds(out_chair_gate_grid(prior_best), (), -np.inf), "coverage-gates")
        search(nearby_geometries(prior_best, .5), "geometry")
        for config in top_for_geometry(2):
            search(nearby_gates(config), "gate")
        search(nearby_geometries(ranked()[0][0], .25), "geometry-fine")
        search(refine(top_for_geometry(2)), "refine")
        if scene == OUT_CHAIR:
            search(coverage_thresholds(top_for_geometry(12), (.95, .98, .99), -np.inf), "coverage-refine")
    else:
        search(parameter_grid(quick), "grid")
    if not (quick or previous):
        if scene in ("ogre", OUT_CHAIR):
            search(wide_grid(), f"{scene}-wide")
            search(coverage_thresholds(top_for_geometry(12)), "coverage-thresholds")
            for config in top_for_geometry(3):
                search(nearby_geometries(config, .5), f"{scene}-geometry")
            search(nearby_gates(ranked()[0][0]), f"{scene}-gate")
        distinct = {}
        for config, row in ranked():
            distinct.setdefault(row["mask_sha256"], config)
        search(refine(list(distinct.values())[:4]), "refine")
        if scene in ("ogre", OUT_CHAIR):
            search(coverage_thresholds(top_for_geometry(8)), "coverage-refine")
    best, result = ranked()[0]
    if scene in ("ogre", OUT_CHAIR) and library:
        top_masks = {}
        for config, row in ranked():
            if row["mask_sha256"] != result["mask_sha256"]:
                top_masks.setdefault(row["mask_sha256"], (config, row))
            if len(top_masks) == 3:
                break
        for config, row in top_masks.values():
            points = np.concatenate([observed, candidate[selected(config)]])
            indices = fps_sampling(np.ascontiguousarray(points, dtype=np.float32), EVAL_COUNT, start_idx=0)
            if hashlib.sha256(indices.astype("<i4").tobytes()).hexdigest() != row["indices_sha256"]:
                raise ValueError(f"A top {scene} configuration changed under canonical FPS")
    write_json(out / "best_config.json", asdict(best))
    verified = fusion.run_fusion(data["folder"], data["scan"], out / "best_output", best)
    with np.load(out / "best_output/gate_fields.npz") as fields:
        mask_hash = hashlib.sha256(np.packbits(fields["accepted_mask"]).tobytes()).hexdigest()
        fps_hash = hashlib.sha256(fields["evaluation_indices"].astype("<i4").tobytes()).hexdigest()
        if (mask_hash, fps_hash) != (result["mask_sha256"], result["indices_sha256"]):
            raise ValueError("Winning mask or indices changed in canonical replay")
    np.testing.assert_allclose([verified["UCD_x10000"], verified["UHD_x100"]],
                               [result["ucd"], result["uhd"]], rtol=1e-12, atol=1e-12)
    output = fusion.read_scan(out / "best_output/eval16384.ply")
    check = record_scores(observed, output, missing, limit)
    if check["fps_covered"] != result["fps_covered"]:
        raise ValueError("Winning coverage changed in canonical replay")
    if scene in ("ogre", OUT_CHAIR):
        added = fusion.read_scan(out / "best_output/native.ply")[len(observed):]
        actual_coverage = int(np.count_nonzero(cKDTree(added).query(missing)[0] <= limit))
        actual_hits = int(np.count_nonzero(cKDTree(missing).query(added)[0] <= limit))
        if (actual_coverage, actual_hits) != (result["native_covered"], result["native_hit"]):
            raise ValueError("Winning native coverage or precision changed in canonical replay")

    with (out / "sweep.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, (*PARAMETERS, "accepted", "native_hit", "native_covered",
                                         "ucd", "uhd", "fps_covered", "eligible",
                                         "mask_sha256", "indices_sha256"))
        writer.writeheader()
        for config, row in results.items():
            writer.writerow({name: getattr(config, name) for name in PARAMETERS}
                            | row | {"eligible": satisfies(row)})
    summary = dict(
        scene=scene, missing_gt_points=len(missing), tolerance=limit, observed_points=len(observed),
        input_hashes=data["hashes"], original_native_covered=original_native, source_upper_bound=source_bound,
        baselines=data["comparators"], default=default, best=result, best_config=asdict(best),
        total_configurations=len(results), distinct_masks=len(mask_results),
        exact_fps_evaluations=sum("ucd" in row for row in mask_results.values()),
        eligible_configurations=sum(satisfies(row) for row in results.values()),
        canonical_final_replay=True, previous_run=str(previous) if previous else None,
        seconds=time.monotonic() - started,
    )
    write_json(out / "summary.json", summary)
    print(scene, "DONE", result["ucd"], result["uhd"],
          f"FPS missing coverage {result['fps_covered']}/{len(missing)}",
          f"{summary['seconds']:.1f}s", flush=True)
    return summary


def main():
    global ORIGINAL_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=ORIGINAL_ROOT)
    parser.add_argument("--scene", choices=SCENES, action="append")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--quick", action="store_true", help="Run a small subset of the grid")
    parser.add_argument("--fps-library", type=Path, help="Optional verified exact FPS accelerator")
    parser.add_argument("--refine-from", type=Path, help="Start a neighborhood search from a previous sweep")
    parser.add_argument("--ogre-run", type=Path, help="Completed Ogre main experiment with frozen inputs")
    args = parser.parse_args()
    ORIGINAL_ROOT = args.root.expanduser().resolve()
    os.environ["POINTCLOUD_COMPLETION_ROOT"] = str(ORIGINAL_ROOT)
    if version("fpsample") != "1.0.2":
        raise RuntimeError("The paper uses fpsample 1.0.2")
    scenes = list(dict.fromkeys(args.scene or [scene for scene in SCENES if scene not in ("ogre", OUT_CHAIR)]))
    if "ogre" in scenes and args.ogre_run is None:
        parser.error("--scene ogre requires --ogre-run")
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    print("START", os.uname().nodename, work, scenes, flush=True)
    if args.workers == 1:
        summaries = [tune_scene(args.root, scene, work, args.quick, args.fps_library,
                                args.refine_from, args.ogre_run)
                     for scene in scenes]
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(scenes))) as pool:
            futures = [pool.submit(tune_scene, args.root, scene, work, args.quick, args.fps_library,
                                   args.refine_from, args.ogre_run)
                       for scene in scenes]
            summaries = [future.result() for future in futures]
    write_json(work / "summary.json", summaries)
    print("CONSENSUS_SWEEP_COMPLETE", work / "summary.json", flush=True)


if __name__ == "__main__":
    main()
