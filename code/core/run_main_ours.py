#!/usr/bin/env python3
"""Run the 18 paper Ours scenes using the installed AutoDL model snapshots."""

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


ROOT = Path(os.environ.get("POINTCLOUD_COMPLETION_ROOT", Path.cwd())).expanduser().resolve()
LOGS = ROOT / "restore_logs"
PAPER = ROOT / "paper_results_materials/paper_results_18_objects"
RUNS = ROOT / "runs"
FRESH = RUNS / "GENPC_LSG_FRESH_OFFICIAL_E2E_20261012_V1_CONTROL"
RED = RUNS / "GENPC_LSG_SAME_INPUT_PILOT_06127_20261012_V1_CONTROL"
SYN = RUNS / "GENPC_LSG_SYNTHETIC_20261012_V1_CONTROL"
VARIANTS = {
    "GENPC_LSG_SYNTHETIC_POSE_PROMPT_20261013_V2": ("run_synthetic_pose_prompt_paired_batch.py", 42),
    "GENPC_LSG_SYNTHETIC_THREE_SEED47_20261013_V1": ("rerun_three_pose_prompt_seed47.py", 47),
    "GENPC_LSG_SYNTHETIC_BUNNY_SCULPTURE47_20261013_V1": ("rerun_bunny_sculpture_prompt_seed47.py", 47),
}
ROLES = ("source", "43", "44", "45")
METRICS = ("UCD_x10000", "UHD_x100")
DEPTH_FILES = ("depth.png", "raw_depth.png", "mask.png", "point_uv.npy", "viewpoint.npy", "camera.pth")
GIB = 2**30


def configure_root(root):
    global ROOT, LOGS, PAPER, RUNS, FRESH, RED, SYN
    ROOT = Path(root).expanduser().resolve()
    os.environ["POINTCLOUD_COMPLETION_ROOT"] = str(ROOT)
    LOGS = ROOT / "restore_logs"
    PAPER = ROOT / "paper_results_materials/paper_results_18_objects"
    RUNS = ROOT / "runs"
    FRESH = RUNS / "GENPC_LSG_FRESH_OFFICIAL_E2E_20261012_V1_CONTROL"
    RED = RUNS / "GENPC_LSG_SAME_INPUT_PILOT_06127_20261012_V1_CONTROL"
    SYN = RUNS / "GENPC_LSG_SYNTHETIC_20261012_V1_CONTROL"


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(str(message))


def check_file(path, expected):
    require(path.is_file() and digest(path) == expected, f"文件与原记录不符 {path}")


def link(path, target):
    require(target.exists(), f"找不到 {target}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)


def load(path, work=None):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if work:
        # Archived controllers set the compiler to the old Conda prefix on import.
        os.environ.update(CUDA_HOME=os.environ.get("CUDA_124_HOME", "/usr/local/cuda"),
                          TORCH_EXTENSIONS_DIR=str(work / "torch_extensions"),
                          HF_MODULES_CACHE=str(work / "hf_modules"), HF_HUB_OFFLINE="1",
                          TRANSFORMERS_OFFLINE="1", MAX_JOBS="4")
        for k in ("RMBG_MODEL_PATH", "DINOV3_MODEL_PATH", "DINOV3_LOCAL_WEIGHTS"):
            os.environ.pop(k, None)
    return module


def plan_jobs():
    paper = read(PAPER / "metrics_exact.json")
    rows = {r["key"]: r for r in paper["records"] if r["method"] == "Ours"}
    red, syn = read(RED / "audit.json"), read(SYN / "audit.json")
    check_file(FRESH / "run_strict.py", red["pipeline_source"]["sha256"])
    check_file(SYN / "pipeline_impl.py", syn["pipeline_sha256"])
    keys = ["redwood_" + s for s in red["approved_scenes"]]
    keys += [s["key"] for s in paper["scene_order"]["Synthetic"] if s["key"] != "synthetic_ogre"]
    keys.append("synthetic_ogre")
    require(len(keys) == len(set(keys)) == 18 and set(keys) == set(rows), "主表的 18 个样本不齐")
    jobs = []
    for key in keys:
        row = rows[key]
        scene, family = row["scene_id"], row["dataset"]
        redwood = family == "Redwood"
        audit = (red if redwood else syn)["input_files"][scene]
        require(row["input_sha256"] == audit["raw_scan"], f"{key} 生成输入与论文查询不同")
        raw = ROOT / "data/upload" / ("redwood" if redwood else "plyobj") / "indata" / (scene + ".ply")
        check_file(raw, row["input_sha256"])
        source = Path(row["output_path_original"]).parent.parent.name
        if redwood:
            require(source == RED.name.removesuffix("_CONTROL"), source)
            record_path = RED / "inputs" / scene / "image_generation.json"
            image_recipe, seed = "redwood", 42
        elif scene == "ogre":
            ogre_archive = PAPER / "ablation/Ogre_20261021/artifacts"
            provenance = read(ogre_archive / "frozen_inputs/provenance.json")
            source = Path(read(ogre_archive / "provenance.json")["root"]).name
            require(provenance["reference_seeds"] == [43, 44, 45], "Ogre 来源不符")
            record_path = SYN / "inputs/ogre/image_generation.json"
            image_recipe, seed = "ogre", 42
        else:
            image_recipe, seed = VARIANTS[source]
            record_path = RUNS / source / "inputs" / scene / "image_generation.json"
        record = read(record_path)
        require(record["raw_scan_sha256"] == row["input_sha256"] and
                record.get("image_seed", record.get("image_global_seed")) == seed, f"{key} 图像记录不符")
        prompt = record["prompt"]
        if scene == "ogre":
            prompt = load(SYN / "run_ogre_prompt_control.py").PROMPT
            for name in DEPTH_FILES:
                check_file(record_path.parent / name, record["files"][name])
        jobs.append(dict(key=key, scene=scene, family=family, recipe=image_recipe, seed=seed,
                         prompt=prompt, raw=str(raw), raw_sha=row["input_sha256"],
                         input_count=record["raw_point_count"], archived_image_record=str(record_path),
                         archived_image_sha=(provenance["image_sha256"] if scene == "ogre" else
                             record.get("generated_image_sha256") or record["files"]["img.png"]),
                         archived_source=source, archived={k: row[k] for k in METRICS}))
    return jobs


def prepare(work):
    reports = sorted(LOGS.glob("vase06127_*/REPORT_CN.md"), reverse=True)
    vase = next((p.parent for p in reports if p.read_text().strip().endswith("VASE_06127_E2E_PASSED")), None)
    require(vase, "找不到已完成的 Vase 模型运行")
    model_paths = read(vase / "model_paths.json")
    adapter = load(vase / "run_vase.py")
    for repo, entry in adapter.model_plan(adapter.PACKAGES).items():
        require(model_paths[repo]["revision"] == entry["revision"] and
                Path(model_paths[repo]["directory"]).samefile(entry["directory"]), f"已通过的模型路径变化 {repo}")
        for item in entry["files"]:
            require(adapter.present(entry["directory"] / item["name"], item["bytes"]),
                    entry["directory"] / item["name"])
    jobs = plan_jobs()
    code = work / "official_checkout"
    code.mkdir()
    fresh = read(FRESH / "audit.json")["official_files"]
    for other in (read(RED / "audit.json"), read(SYN / "audit.json")):
        require(all(other["official_files"].get(k) == v for k, v in fresh.items()
                    if not k.startswith("data/")), "归档入口的源码不一致")
    replacements = {
        "tools/qwen_depth.py": ("pipeline_path=", adapter.QWEN, model_paths[adapter.QWEN]["directory"]),
        "tools/trells_2.py": ("Trellis2ImageTo3DPipeline.from_pretrained(", adapter.TRELLIS,
                               str(vase / "trellis2_weights")),
    }
    for name, sha in fresh.items():
        if name.startswith("data/"):
            continue
        original = FRESH / "official_checkout" / name
        check_file(original, sha)
        target = code / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        if name in replacements:
            prefix, old, new = replacements[name]
            adapter.replace_path_literal(target, prefix, old, new)
        require(digest(target) == digest(vase / "official_checkout" / name), f"模型绑定与已跑通的代码不同 {name}")
    for name in ("models/TRELLIS.2", "models/nunchaku-qwen-image-edit-2509", "briaai/RMBG-2.0"):
        link(code / name, (vase / "official_checkout" / name).resolve(strict=True))
    require((vase / "trellis2_weights/pipeline.json").is_file(), "找不到已通过的 TRELLIS 配置")
    for job in jobs:
        target = code / "data" / (job["scene"] + ".ply")
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(job["raw"], target)
        check_file(target, job["raw_sha"])
    write(work / "plan.json", {"vase_model_run": str(vase), "jobs": jobs})


def steps(job):
    if job["scene"] == "ogre":
        return ["image"] + [step + "_" + role for role in ROLES for step in ("generate", "register")] + [
            "review", "build", "evaluate", "consensus"]
    return ["image", "generate"] + ["register_" + r for r in ROLES] + ["build", "evaluate", "consensus"]


def step_root(work, job, step):
    return work / "scenes" / job["key"] / step


def done(work, job, step):
    return read(step_root(work, job, step) / "done.json")


def finished_attempt(work, job, step):
    return work / done(work, job, step)["attempt"]


def standard_stage(work, job, step, attempt):
    scene = job["scene"]
    core = load(FRESH / "run_strict.py", work)
    core.C, core.CODE, core.O, core.INPUTS = work, work / "official_checkout", attempt / "output", attempt / "inputs"
    out = core.O / scene
    out.mkdir(parents=True)
    if step == "image":
        core.INPUTS.mkdir()
        if job["recipe"] == "redwood":
            core.image(scene)
        else:
            recipe = load(SYN / job["recipe"], work)
            batch = getattr(recipe, "batch", recipe)
            batch.OUT, batch.CODE, batch.INPUTS = core.O, core.CODE, core.INPUTS
            batch.impl = lambda: core
            recipe.image(scene)
        record = core.INPUTS / scene / "image_generation.json"
        data = read(record)
        require(data["raw_scan_sha256"] == job["raw_sha"] and data["prompt"] == job["prompt"] and
                data["raw_point_count"] == job["input_count"] and
                data.get("image_seed", data.get("image_global_seed")) == job["seed"], f"{scene} 图像协议不同")
        return [record, core.INPUTS / scene / "img.png"]
    if step == "generate":
        prior = finished_attempt(work, job, "image")
        shutil.copytree(prior / "inputs" / scene, core.INPUTS / scene)
        core.generate(scene)
        record = out / "generation.json"
        roles = read(record)["candidates"]
        require([(r["role"], r["seed"]) for r in roles] == list(zip(ROLES, (42, 43, 44, 45))), record)
        glbs = [out / "raw" / role / scene / (scene + "_trellis_2.glb") for role in ROLES]
        return [record, core.INPUTS / scene / "prepared_input.json", *glbs]
    generated = finished_attempt(work, job, "generate")
    core.INPUTS = generated / "inputs"
    if step.startswith("register_"):
        role = step.removeprefix("register_")
        assets = Path("raw") / role / scene
        for name in ("color_point.ply", scene + "_trellis_2.glb"):
            link(out / assets / name, generated / "output" / scene / assets / name)
        core.register(scene, role)
        reg = out / ("registration_" + role)
        return [reg / n for n in ("manifest.json", "aligned.npz", "post_rng.pt", "official_fused.ply")]
    require(step == "build", step)
    shutil.copyfile(generated / "output" / scene / "generation.json", out / "generation.json")
    for role in ROLES:
        name = "registration_" + role
        link(out / name, finished_attempt(work, job, "register_" + role) / "output" / scene / name)
    core.build(scene)
    check_file(out / "delivery.tar.gz", read(out / "DELIVERY_READY.json")["archive_sha256"])
    return [out / n for n in ("E_GMM_native.ply", "E_GMM_eval.ply", "evaluation.json", "delivery.tar.gz")]


def ogre_review(files, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(3, 4, figsize=(13, 9))
    clouds = []
    for file in files:
        with np.load(file) as data:
            clouds.append((data["source_pcd_xyz"], data["target_pcd_xyz"]))
    bounds = np.concatenate([points for pair in clouds for points in pair])
    lo, hi = bounds.min(axis=0), bounds.max(axis=0)
    for col, (obs, pred) in enumerate(clouds):
        for row, (x, y) in enumerate(((0, 1), (0, 2), (1, 2))):
            ax = axes[row, col]
            ax.scatter(pred[::12, x], pred[::12, y], s=1, c="#2976a1", alpha=.35)
            ax.scatter(obs[::3, x], obs[::3, y], s=1.5, c="#c94b23", alpha=.7)
            ax.set(xlim=(lo[x], hi[x]), ylim=(lo[y], hi[y]), aspect="equal",
                   xlabel="XYZ"[x], ylabel="XYZ"[y])
            if row == 0:
                ax.set_title(ROLES[col])
    fig.suptitle("Ogre registration | orange: observed scan   blue: registered generation")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def ogre_stage(work, job, step, attempt):
    scene = "ogre"
    code = work / "official_checkout"
    reg = load(SYN / "run_ogre_new_image_registration.py", work)
    gate = load(SYN / "run_ogre_new_reference_gate.py", work)
    reg.CODE = gate.CODE = code
    sys.path.insert(0, str(code))
    os.chdir(code)
    if step == "image":
        import yaml
        from PIL import Image
        from tools.qwen_depth import Qwen_depth
        inp = attempt / "inputs" / scene
        inp.mkdir(parents=True)
        historical = Path(job["archived_image_record"])
        for name in DEPTH_FILES:
            shutil.copyfile(historical.parent / name, inp / name)
            check_file(inp / name, read(historical)["files"][name])
        cfg = yaml.safe_load((code / "configs/config.yaml").read_text())
        model = Qwen_depth(cfg["device"])
        model._build_prompt = lambda _: job["prompt"]
        reg.seed(42)
        with Image.open(inp / "depth.png") as depth:
            model.generate(depth, "ogre figurine", size=cfg["generate_res"], cfg_scale=4.0).save(inp / "img.png")
        record = inp / "image_generation.json"
        write(record, dict(raw_scan_sha256=job["raw_sha"], prompt=job["prompt"], image_seed=42,
                           depth_sha256=digest(inp / "depth.png"), image_sha256=digest(inp / "img.png"),
                           archived_image_sha256=job["archived_image_sha"], fixed_historical_depth=True))
        return [record, inp / "img.png"]
    if step == "generate_source":
        import torch
        import yaml
        from munch import Munch
        from ScaleAdapter import ScaleAdapter
        from utils.dataUtils import load_xyz
        asset = attempt / "source/raw/ogre"
        shutil.copytree(finished_attempt(work, job, "image") / "inputs/ogre", asset)
        cfg = Munch.fromDict(yaml.safe_load((code / "configs/config.yaml").read_text()))
        cfg.output_path = str(asset.parent)
        adapter = ScaleAdapter(cfg)
        reg.seed(42)
        xyz, _ = load_xyz(str(code / "data/ogre.ply"))
        adapter.scaleAdapter(torch.as_tensor(xyz, dtype=torch.float32, device=cfg.device), scene)
        record = attempt / "source/generation.json"
        write(record, {"seed": 42, "glb_sha256": digest(asset / "ogre_trellis_2.glb")})
        return [record, *(asset / n for n in ("img_sam.png", "color_point.ply", "ogre_trellis_2.glb"))]
    gate.SOURCE = finished_attempt(work, job, "generate_source") / "source"
    if step.startswith("generate_"):
        seed = int(step.split("_")[1])
        gate.OUT = attempt / "gate"
        gate.generate(seed)
        ref = gate.OUT / "refs" / str(seed)
        return [ref / "generation.json", ref / "raw/ogre/ogre_trellis_2.glb"]
    if step.startswith("register_"):
        role = step.removeprefix("register_")
        raw = (gate.SOURCE if role == "source" else
               finished_attempt(work, job, "generate_" + role) / "gate/refs" / role) / "raw/ogre"
        reg.OUT = attempt / "registration"
        link(reg.OUT / "raw/ogre", raw)
        reg.register("own_rgb")
        return [reg.OUT / "own_rgb.npz", reg.OUT / "own_rgb/report.json"]
    alignments = [finished_attempt(work, job, "register_" + r) / "registration/own_rgb.npz" for r in ROLES]
    if step == "review":
        plot = attempt / "registration.png"
        ogre_review(alignments, plot)
        write(attempt / "review_inputs.json", {role: digest(p) for role, p in zip(ROLES, alignments)})
        return [plot, attempt / "review_inputs.json"]
    require(step == "build", step)
    gate.OUT = attempt / "output/ogre"
    gate.OUT.mkdir(parents=True)
    approval = read(work / "scenes" / job["key"] / "registration_review.json")
    require(approval["approved_for_gmm"] and approval["aligned_sha256"] ==
            {role: digest(p) for role, p in zip(ROLES, alignments)}, "Ogre 配准审阅与当前候选不同")
    write(gate.OUT / "registration_review.json", approval)
    for role, file in zip(ROLES, alignments):
        link(gate.OUT / ("source.npz" if role == "source" else "ref_" + role + ".npz"), file)
    gate.build()
    return [gate.OUT / n for n in ("E_GMM_native.ply", "fusion_report.json", "gate_fields.npz", "spatial_models.npz")]


def evaluate(work, job, attempt):
    import numpy as np
    import open3d as o3d
    from fpsample import fps_sampling
    from scipy.spatial import cKDTree

    scene = job["scene"]
    out = finished_attempt(work, job, "build") / "output" / scene
    native_file = out / "E_GMM_native.ply"
    native_cloud = o3d.io.read_point_cloud(str(native_file))
    native = np.asarray(native_cloud.points)
    query_path = Path(job["raw"])
    check_file(query_path, job["raw_sha"])
    query = np.asarray(o3d.io.read_point_cloud(str(query_path)).points).copy()
    if scene == "ogre":
        aligned = finished_attempt(work, job, "register_source") / "registration/own_rgb.npz"
    else:
        aligned = finished_attempt(work, job, "register_source") / "output" / scene / "registration_source/aligned.npz"
    with np.load(aligned) as source, np.load(out / "gate_fields.npz") as gate:
        observed, candidates = source["source_pcd_xyz"], source["target_pcd_xyz"]
        mask, scores = gate["mask"], gate["ratio"]
        require(len(observed) == len(query) == job["input_count"] and len(candidates) == len(mask) == 163840,
                f"{scene} 观测或候选点数不同")
        require(np.isfinite(scores).all(), f"{scene} GMM 打分异常")
        np.testing.assert_array_equal(mask, scores > 0)
        np.testing.assert_array_equal(native[:len(observed)], observed)
        np.testing.assert_array_equal(native[len(observed):], candidates[mask])
        require(np.isfinite(query).all() and np.isfinite(native).all(), f"{scene} 坐标异常")
        # Registration preserves the scan up to numeric IO/transform precision.
        query_error = max(cKDTree(observed).query(query, workers=4)[0].max(),
                          cKDTree(query).query(observed, workers=4)[0].max())
        require(query_error < 1e-6, f"{scene} 生成观测和主表查询不一致 {query_error}")
        accepted = int(mask.sum())
    if scene == "ogre":
        require(len(native) >= 16384, "Ogre 原生点数不足")
        indices = (np.arange(16384) if len(native) == 16384 else
                   fps_sampling(np.ascontiguousarray(native, dtype=np.float32), 16384, start_idx=0))
        sampled = o3d.geometry.PointCloud()
        sampled.points = o3d.utility.Vector3dVector(native[indices])
        sampled.colors = o3d.utility.Vector3dVector(np.asarray(native_cloud.colors)[indices])
        eval_file = attempt / "E_GMM_eval.ply"
        require(o3d.io.write_point_cloud(str(eval_file), sampled), eval_file)
    else:
        eval_file = out / "E_GMM_eval.ply"
        report = read(out / "evaluation.json")
        require(report["official_postprocess_replay_exact"], "配对融合内部校验失败")
        check_file(eval_file, report["output_hashes"][eval_file.name])
    evaluated = np.asarray(o3d.io.read_point_cloud(str(eval_file)).points).copy()
    require(evaluated.shape == (16384, 3) and np.isfinite(evaluated).all(), eval_file)
    distance = cKDTree(evaluated).query(query, eps=0, workers=4)[0]
    row = {"key": job["key"], "dataset": job["family"], "input_sha256": job["raw_sha"],
           "observed_count": len(query), "candidate_count": 163840, "accepted": accepted,
           "native_count": len(native), "eval_count": len(evaluated), "query_observation_max": float(query_error),
           "native": str(native_file), "eval": str(eval_file), "eval_sha256": digest(eval_file)}
    for k, value in zip(METRICS, (np.mean(distance**2) * 1e4, distance.max() * 100)):
        row[k], row["archived_" + k] = float(value), job["archived"][k]
        row["delta_" + k] = float(value) - job["archived"][k]
    write(attempt / "metrics.json", row)
    return [attempt / "metrics.json", eval_file]


def complete_step(work, job, step, attempt):
    start = time.monotonic()
    if step == "consensus":
        from consensus_guided_fusion import run_fusion

        build_dir = finished_attempt(work, job, "build") / "output" / job["scene"]
        check_file(Path(job["raw"]), job["raw_sha"])
        destination = attempt / "fusion"
        report = run_fusion(build_dir, Path(job["raw"]), destination)
        require(report["eval_count"] == 16384, f"{job['key']} 共识融合输出不足 16384 点")
        outputs = [destination / name for name in ("native.ply", "eval16384.ply", "gate_fields.npz", "report.json")]
    elif step == "evaluate":
        outputs = evaluate(work, job, attempt)
    elif job["scene"] == "ogre":
        outputs = ogre_stage(work, job, step, attempt)
    else:
        outputs = standard_stage(work, job, step, attempt)
    artifacts = {}
    for path in outputs:
        require(path.is_file() and path.stat().st_size, f"阶段产物缺失 {path}")
        artifacts[str(path.relative_to(work))] = path.stat().st_size
    write(step_root(work, job, step) / "done.json",
          {"attempt": str(attempt.relative_to(work)), "outputs_bytes": artifacts,
           "seconds": time.monotonic() - start})


def checked_step(work, job, step):
    if not (step_root(work, job, step) / "done.json").is_file():
        return False
    mark = done(work, job, step)
    for filename, size in mark["outputs_bytes"].items():
        path = work / filename
        require(path.is_file() and path.stat().st_size == size, f"已完成阶段的产物变动 {path}")
    return True


def summarize(work, jobs):
    rows = []
    for job in jobs:
        if checked_step(work, job, "consensus"):
            p = finished_attempt(work, job, "evaluate") / "metrics.json"
            row = read(p)
            fusion = finished_attempt(work, job, "consensus") / "fusion"
            report = read(fusion / "report.json")
            row.update(consensus_accepted=report["accepted"], consensus_masked=report["observation_masked"],
                       consensus_native=str(fusion / "native.ply"), consensus_eval=str(fusion / "eval16384.ply"),
                       consensus_UCD_x10000=report["UCD_x10000"], consensus_UHD_x100=report["UHD_x100"])
            row["compute_minutes"] = round(sum(done(work, job, s)["seconds"] for s in steps(job)) / 60, 2)
            rows.append(row)
            for label, path in (("native.ply", Path(row["native"])), ("eval16384.ply", Path(row["eval"])),
                                ("metrics.json", p), ("consensus", fusion)):
                shortcut = work / "results" / job["key"] / label
                if shortcut.is_symlink():
                    require(shortcut.resolve() == path.resolve(), shortcut)
                else:
                    link(shortcut, path)
    if rows:
        tmp = work / "metrics.csv.tmp"
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(work / "metrics.csv")
        means = {}
        for family in ("Redwood", "Synthetic"):
            part = [r for r in rows if r["dataset"] == family]
            if part:
                means[family] = {k: sum(r[k] for r in part) / len(part)
                                 for k in (*METRICS, *["archived_" + k for k in METRICS],
                                           *["consensus_" + k for k in METRICS])}
                means[family]["completed"] = len(part)
                means[family]["planned"] = sum(j["family"] == family for j in jobs)
        write(work / "dataset_means.json", means)
    return len(rows)


def drive(work, lockfd):
    # Parent transfers the flock to this process. Keep it for a normal lifetime.
    os.fstat(lockfd)
    jobs = read(work / "plan.json")["jobs"]
    total = len(jobs)
    log = work / "run.log"
    try:
        for job in jobs:
            for step in steps(job):
                if checked_step(work, job, step):
                    continue
                if job["scene"] == "ogre" and step == "build":
                    if not (work / "scenes/synthetic_ogre/registration_review.json").is_file():
                        preview = finished_attempt(work, job, "review") / "registration.png"
                        n = summarize(work, jobs)
                        write(work / "status.json", dict(state="OGRE_REVIEW", completed=n, total=total,
                                                         preview=str(preview)))
                        print(f"Ogre 配准图已生成 {preview}\n请在查看后运行 approve-ogre。", flush=True)
                        return
                if step.startswith("generate") and shutil.disk_usage(ROOT).free < 15 * GIB:
                    raise RuntimeError("数据盘不足 15 GiB。扩容后用 start 继续当前批次。")
                if step == "image":
                    check_file(work / "official_checkout/data" / (job["scene"] + ".ply"), job["raw_sha"])
                folder = step_root(work, job, step)
                attempt = folder / ("try_" + stamp())
                attempt.mkdir(parents=True)
                log = attempt / "stage.log"
                started = time.time()
                n = sum((step_root(work, j, "consensus") / "done.json").is_file() for j in jobs)
                write(work / "status.json", dict(state="RUNNING", pid=os.getpid(), sample=job["key"],
                         step=step, completed=n, total=total, log=str(log), since_unix=started))
                print(f"{n}/{total}  {job['key']}  {step}  {log}", flush=True)
                cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "_stage",
                       "--work", str(work), "--key", job["key"], "--step", step, "--attempt", str(attempt)]
                # A surviving worker also holds the lock while committing its checkpoint.
                with log.open("wb") as f:
                    subprocess.run(cmd, cwd=attempt, stdin=subprocess.DEVNULL, stdout=f,
                                   stderr=subprocess.STDOUT, check=True, pass_fds=(lockfd,))
                require(checked_step(work, job, step), log)
                print(f"完成 {job['key']} {step}  {time.time()-started:.0f}s", flush=True)
            summarize(work, jobs)
        n = summarize(work, jobs)
        require(n == total, "缺少样本")
        write(work / "status.json", dict(state="OURS_MAIN_COMPLETE", completed=n, total=total,
                                         metrics=str(work / "metrics.csv"), means=str(work / "dataset_means.json")))
        print(f"OURS_MAIN_18_COMPLETE  {work / 'metrics.csv'}", flush=True)
    except BaseException as exc:
        n = sum((step_root(work, j, "consensus") / "done.json").is_file() for j in jobs)
        write(work / "status.json", dict(state="STOPPED", sample=job["key"], step=step, completed=n,
                                         total=total, log=str(log), error=str(exc)))
        traceback.print_exc()
        raise


def active_work():
    pointer = LOGS / "main_ours_current.json"
    if pointer.is_file():
        work = Path(read(pointer)["work"])
        require(work.is_dir() and work.parent == LOGS and work.name.startswith("main_ours_"), work)
        return work
    return None


def status(work):
    if work is None:
        print("还没有正式批次")
        return
    print(f"批次目录 {work}")
    p = work / "status.json"
    if p.exists():
        st = read(p)
        print(json.dumps(st, ensure_ascii=False, indent=2))
        if st["state"] == "RUNNING":
            try:
                args = Path(f"/proc/{st['pid']}/cmdline").read_bytes().split(b"\0")
            except (FileNotFoundError, ProcessLookupError):
                args = []
            if os.fsencode(work) not in args or b"_drive" not in args:
                print("上次队列进程已退出，运行 start 会从检查点继续。")
        if st.get("log"):
            path = Path(st["log"])
            if path.is_file():
                with path.open("rb") as f:
                    f.seek(max(0, path.stat().st_size - 8000))
                    lines = f.read().decode(errors="replace").replace("\r", "\n").splitlines()
                for line in [s for s in lines if s.strip()][-9:]:
                    print(line[:600])
    table = work / "metrics.csv"
    if table.exists():
        with table.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        total = len(read(work / "plan.json")["jobs"])
        if 0 < len(rows) < total:
            mean = sum(float(r["compute_minutes"]) for r in rows) / len(rows)
            print(f"已评估 {len(rows)}/{total}，已完成样本平均计算 {mean:.1f} 分钟。"
                  f"按当前批次估算，余下约 {mean * (total-len(rows))/60:.1f} 小时（含 CPU 阶段）。")
    print(f"数据盘可用 {shutil.disk_usage(ROOT).free / GIB:.2f} GiB")


def snapshot_fusion(work):
    # Older baseline batches already contain the four registrations and both fits.
    # Pin one fusion implementation for all scenes in this batch, including resumes.
    target = work / "consensus_guided_fusion.py"
    installed = Path(__file__).with_name(target.name)
    if not target.is_file():
        tmp = target.with_suffix(".tmp")
        shutil.copyfile(installed, tmp)
        tmp.replace(target)
    elif installed.is_file() and digest(installed) != digest(target):
        print(f"当前批次沿用已有融合代码 {digest(target)[:12]}，新版本 {digest(installed)[:12]} "
              "在本批次不会生效。可在新目录对已有配准单独重跑融合。", file=sys.stderr, flush=True)


def launch(approve, only=None, fresh=False, extend=False):
    LOGS.mkdir(parents=True, exist_ok=True)
    require(not (approve and fresh), "approve-ogre 不能与 --fresh 同时使用")
    require(not (extend and (approve or fresh or only)), "extend 不能与其他启动选项同时使用")
    with (LOGS / "main_ours_batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("已有批次在运行")
            status(active_work())
            return
        work = active_work()
        if extend:
            require(work is not None, "没有可扩展的正式批次")
            saved = read(work / "plan.json")
            old_jobs = saved["jobs"]
            require(len(old_jobs) < 18, "当前计划已包含全部 18 个样本")
            full_jobs = plan_jobs()
            by_key = {job["key"]: job for job in full_jobs}
            require(all(by_key.get(job["key"]) == job for job in old_jobs),
                    "当前两样本计划与归档不一致，停止扩展以保护已完成结果")
            prior_state = read(work / "status.json")["state"]
            require(prior_state in {"OURS_MAIN_COMPLETE", "STOPPED", "RUNNING"},
                    f"当前状态不能扩展 {prior_state}")
            write(work / "plan.json", {**saved, "jobs": full_jobs})
            completed = sum((step_root(work, job, "consensus") / "done.json").is_file()
                            for job in full_jobs)
            write(work / "status.json", {"state": "EXTENDED_READY", "completed": completed,
                                          "total": len(full_jobs), "previous_state": prior_state,
                                          "metrics": str(work / "metrics.csv")})
            snapshot_fusion(work)
            work_copy = work / "runner.py"
            if digest(Path(__file__)) != digest(work_copy):
                version = work / ("runner_" + stamp() + ".py")
                shutil.copyfile(Path(__file__), version)
            else:
                version = work_copy
            with (work / "run.log").open("ab") as log:
                process = subprocess.Popen([sys.executable, "-u", str(version), "_drive", "--work", str(work),
                                            "--lock-fd", str(lock.fileno())], cwd=work,
                                           pass_fds=(lock.fileno(),), stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            print(f"OURS_MAIN_EXTENDED_STARTED  PID={process.pid}\n批次目录 {work}\n队列日志 {work / 'run.log'}")
            return
        work = None if fresh else work
        if work is None:
            require(not approve, "请先启动正式复现")
            work = LOGS / ("main_ours_" + stamp())
            work.mkdir()
            shutil.copyfile(Path(__file__), work / "runner.py")
            prepare(work)
            if only:
                wanted = [name.strip() for name in only.split(",") if name.strip()]
                plan = read(work / "plan.json")
                available = {job["key"] for job in plan["jobs"]}
                require(wanted and set(wanted) <= available,
                        f"--only 中有未知样本，可选值见 {work / 'plan.json'}")
                plan["jobs"] = [job for job in plan["jobs"] if job["key"] in wanted]
                write(work / "plan.json", plan)
            write(LOGS / "main_ours_current.json", {"work": str(work)})
        snapshot_fusion(work)
        if approve:
            previous = read(work / "status.json")
            require(previous["state"] == "OGRE_REVIEW", "未到 Ogre 配准审阅阶段")
            job = next(j for j in read(work / "plan.json")["jobs"] if j["scene"] == "ogre")
            preview = finished_attempt(work, job, "review")
            write(work / "scenes/synthetic_ogre/registration_review.json",
                  {"approved_for_gmm": True, "reviewed_at": stamp(), "preview_sha256": digest(preview / "registration.png"),
                   "aligned_sha256": read(preview / "review_inputs.json")})
        elif (work / "status.json").exists():
            state = read(work / "status.json")["state"]
            pending_review = state == "OGRE_REVIEW" and not (work / "scenes/synthetic_ogre/registration_review.json").exists()
            complete = state == "OURS_MAIN_COMPLETE" and all(
                checked_step(work, job, "consensus") for job in read(work / "plan.json")["jobs"]
            )
            if pending_review or complete:
                status(work)
                return
        # The entry point snapshots its executable. Pick up explicit fixes on resume.
        if digest(Path(__file__)) != digest(work / "runner.py"):
            version = work / ("runner_" + stamp() + ".py")
            shutil.copyfile(Path(__file__), version)
        else:
            version = work / "runner.py"
        with (work / "run.log").open("ab") as log:
            process = subprocess.Popen([sys.executable, "-u", str(version), "_drive", "--work", str(work),
                                        "--lock-fd", str(lock.fileno())], cwd=work, pass_fds=(lock.fileno(),),
                                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
        print(f"OURS_MAIN_STARTED  PID={process.pid}\n批次目录 {work}\n队列日志 {work / 'run.log'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "extend", "status", "approve-ogre", "_drive", "_stage"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--key")
    parser.add_argument("--step")
    parser.add_argument("--attempt", type=Path)
    parser.add_argument("--lock-fd", type=int)
    parser.add_argument("--only", help="只运行逗号分隔的样本 key，例如 redwood_06127,synthetic_horse")
    parser.add_argument("--fresh", action="store_true", help="忽略当前批次并建立新的输出目录")
    args = parser.parse_args()
    configure_root(args.root)
    if args.command == "status":
        status(active_work())
    elif args.command in {"start", "extend", "approve-ogre"}:
        launch(approve=args.command == "approve-ogre", only=args.only, fresh=args.fresh,
               extend=args.command == "extend")
    elif args.command == "_drive":
        drive(args.work, args.lock_fd)
    else:
        job = next(j for j in read(args.work / "plan.json")["jobs"] if j["key"] == args.key)
        complete_step(args.work, job, args.step, args.attempt)


if __name__ == "__main__":
    main()
