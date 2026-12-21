#!/usr/bin/env python3
"""Run all 18 frozen A/C/R ablations and the 18 PoinTr inferences in parallel."""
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
PAPER = ROOT / "paper_results_materials/paper_results_18_objects"
REPO = ROOT / "source/PoinTr"


def configure_root(root):
    global ROOT, PAPER, REPO
    ROOT = Path(root).expanduser().resolve()
    os.environ["POINTCLOUD_COMPLETION_ROOT"] = str(ROOT)
    PAPER = ROOT / "paper_results_materials/paper_results_18_objects"
    REPO = ROOT / "source/PoinTr"
METRICS = ("UCD_x10000", "UHD_x100")
ENVIRONMENTS = {"ablation": "trellis2", "pointr": "pointr"}
SEEDS = [202610160, 202610161, 202610162, 202610163, 202610164]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f"文件缺失或 SHA-256 不符：{path}")


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ablation(work):
    import numpy as np
    import open3d as o3d
    from fpsample import fps_sampling
    from scipy.spatial import cKDTree

    def xyz(path):
        points = np.asarray(o3d.io.read_point_cloud(str(path)).points).copy()
        if len(points) == 0 or not np.isfinite(points).all():
            raise ValueError(f"无效点云 {path}")
        return points

    def metric(query, predicted):
        distance = cKDTree(predicted).query(query, workers=4)[0]
        return dict(zip(METRICS, (float(np.mean(distance**2) * 1e4),
                                  float(distance.max() * 100))))

    control = ROOT / "runs/LSG_ABCR_20261016_V1_CONTROL"
    reference_script = control / "run_abcr.py"
    verify(reference_script, "8cc469627a1ffd80de39eca53b0f6188fb770916ec773ddcdbc8a18154f551d5")
    module = import_file("archived_ablation", reference_script)
    if module.SEEDS != SEEDS or len(module.CONFIG["scenes"]) != 17:
        raise ValueError("消融清单与预期不符")
    tasks = list(module.CONFIG["scenes"])
    tasks.append({"key": "synthetic_ogre", "dataset": "Synthetic", "scene": "Ogre"})
    rows = []
    for task in tasks:
        key = task["key"]
        dest = work / key
        dest.mkdir()
        if key == "synthetic_ogre":
            original = PAPER / "ablation/Ogre_20261021/artifacts"
            reference = load(original / "evaluation.json")
            frozen = original / "frozen_inputs"
            for name, expected in reference["source"]["frozen_hashes"].items():
                verify(frozen / name, expected)
            with np.load(frozen / "source.npz") as z:
                obs, pred, pc = (z[n].copy() for n in (
                    "source_pcd_xyz", "target_pcd_xyz", "target_pcd_rgb"))
            verify(original / "C_GMM_native.ply", reference["source"]["archived_native_sha256"])
            original_cloud = o3d.io.read_point_cloud(str(original / "C_GMM_native.ply"))
            np.testing.assert_array_equal(np.asarray(original_cloud.points)[:len(obs)], obs)
            oc = np.asarray(original_cloud.colors)[:len(obs)].copy()
            saved_eval = original / "C_GMM_eval.ply"
        else:
            data, _, _, _ = module.load_scene(task)
            obs, oc, pred, pc = (data[n] for n in (
                "source_pcd_xyz", "source_pcd_rgb", "target_pcd_xyz", "target_pcd_rgb"))
            frozen = Path(task["root"])
            original = ROOT / "runs/LSG_ABCR_20261016_V1" / key
            reference = load(original / "evaluation.json")
            saved_eval = frozen / "E_GMM_eval.ply"

        with np.load(frozen / "spatial_models.npz") as model:
            normalized = (pred - model["center"]) / model["scale"]
            ratio = module.log_density(normalized, model, "shape") - module.log_density(
                normalized, model, "observed")
        with np.load(frozen / "gate_fields.npz") as gate:
            np.testing.assert_allclose(ratio, gate["ratio"], atol=1e-7, rtol=1e-9)
            np.testing.assert_array_equal(ratio > 0, gate["mask"])
        accepted = np.flatnonzero(ratio > 0)
        groups = [("A_ALL", np.arange(len(pred)), None), ("C_GMM", accepted, None)]
        for seed in SEEDS:
            groups.append((f"R_RANDOM_{seed}",
                           np.sort(np.random.default_rng(seed).choice(
                               len(pred), len(accepted), replace=False)), seed))
        expected = {row["group"]: row for row in reference["results"]}
        for group, indices, seed in groups:
            points = np.concatenate((obs, pred[indices]))
            colors = np.concatenate((oc, pc[indices]))
            if len(points) < 16384:
                raise ValueError(f"{key}/{group} 输出点数不足")
            sampled = fps_sampling(np.ascontiguousarray(points, dtype=np.float32),
                                   16384, start_idx=0)
            evaluated = points[sampled]
            if group == "C_GMM":
                np.testing.assert_array_equal(evaluated, xyz(saved_eval))
            scores = metric(obs, evaluated)
            for name in METRICS:
                np.testing.assert_allclose(scores[name], expected[group]["eval_metrics"][name],
                                           rtol=1e-9, atol=1e-9)
            for suffix, xyzs, rgbs in (("native", points, colors),
                                       ("eval", evaluated, colors[sampled])):
                path = dest / f"{group}_{suffix}.ply"
                if not o3d.io.write_point_cloud(str(path), module.cloud(xyzs, rgbs)):
                    raise RuntimeError(f"点云写入失败 {path}")
            np.savez_compressed(dest / f"{group}_indices.npz",
                                accepted_candidate_indices=indices, evaluation_indices=sampled)
            row = {"key": key, "dataset": task["dataset"], "scene": task["scene"],
                   "group": group, "seed": seed, "accepted_count": len(indices),
                   "native_count": len(points), **scores}
            rows.append(row)
            save(work / "partial_results.json", rows)
            print(f"ACR {key} {group} {scores}", flush=True)
    save(work / "results.json", {
        "rows": rows, "groups": len(rows), "scenes": len(tasks),
        "generation_rerun": False, "registration_rerun": False, "gmm_refitted": False,
        "gate_scores_recomputed": True, "fps_rerun": True,
        "scope": "Frozen candidates and GMM parameters; recompute admission, fusion, FPS and metrics.",
    })
    write_csv(work / "metrics.csv", rows)
    return "18 个样本、126 组 A/C/R 消融完成；筛选、拼接、FPS 与指标重算通过。"


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gpu_wait():
    while True:
        status = subprocess.run([
            "nvidia-smi", "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ], text=True, capture_output=True)
        if status.returncode:
            raise RuntimeError(status.stderr.strip())
        if not status.stdout.strip():
            return
        print("PoinTr 等待现有 GPU 进程结束；CPU 消融继续运行。", flush=True)
        time.sleep(20)


def pointr(work):
    import numpy as np
    import open3d as o3d
    from scipy.spatial import cKDTree

    manifest = load(ROOT / "runs/POINTR_GLOBAL2048_17SCENES_20261015_V1/manifest.json")
    ogre = load(ROOT / "runs/POINTR_GLOBAL2048_OGRE_20261021_V1/manifest.json")
    if len(manifest["scenes"]) != 17:
        raise ValueError("PoinTr 原始清单应有 17 个样本")
    checkpoint = REPO / "pretrained/PoinTr_PCN_new.pth"
    config = REPO / "cfgs/PCN_models/PoinTr.yaml"
    inference = REPO / "tools/inference.py"
    for path, expected in ((checkpoint, manifest["checkpoint_sha256"]),
                            (config, manifest["config_sha256"]),
                            (inference, ogre["inference_script_sha256"])):
        verify(path, expected)
    records = list(manifest["scenes"]) + [{
        "key": "synthetic_ogre", "dataset": "synthetic", "scene": "ogre",
        "source_sha256": ogre["source_sha256"], "sampling_seed": ogre["sampling_seed"],
        **{key: value for key, value in ogre["selection"].items()
           if key in ("selected_sha256", "selected_indices_sha256")},
    }]
    inputs, outputs = work / "input_2048", work / "raw"
    inputs.mkdir()
    for row in records:
        dataset = "redwood" if row["dataset"].lower() == "redwood" else "plyobj"
        source = ROOT / "data/upload" / dataset / "indata" / f"{row['scene']}.ply"
        verify(source, row["source_sha256"])
        points = np.asarray(o3d.io.read_point_cloud(str(source)).points).astype(np.float32)
        ids = np.random.RandomState(row["sampling_seed"]).permutation(len(points))[:2048]
        if hashlib.sha256(ids.tobytes()).hexdigest() != row["selected_indices_sha256"]:
            raise ValueError(f"抽样索引与归档不同 {row['key']}")
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points[ids].astype(np.float64))
        selected = inputs / f"{row['key']}.ply"
        if not o3d.io.write_point_cloud(str(selected), cloud):
            raise RuntimeError(f"写入失败 {selected}")
        verify(selected, row["selected_sha256"])
        row["source"] = str(source)
    save(work / "manifest.json", {
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "config_sha256": manifest["config_sha256"],
        "inference_sha256": ogre["inference_script_sha256"], "scenes": records,
    })
    gpu_wait()
    command = [sys.executable, "-u", str(inference), str(config), str(checkpoint),
               "--pc_root", str(inputs), "--out_pc_root", str(outputs), "--device", "cuda:0"]
    print("运行 PoinTr 原始入口，18 个样本，加载一次权重。", flush=True)
    subprocess.run(command, cwd=REPO, check=True)
    reference = {r["key"]: r for r in load(PAPER / "metrics_exact.json")["records"]
                 if r["method"] == "PoinTr"}
    rows = []
    (work / "pointclouds").mkdir()
    for row in records:
        points = np.load(outputs / row["key"] / "fine.npy")
        if points.shape != (16384, 3) or not np.isfinite(points).all():
            raise ValueError(f"无效 PoinTr 输出 {row['key']}")
        original = np.asarray(o3d.io.read_point_cloud(row["source"]).points)
        distances = cKDTree(points).query(original, workers=4)[0]
        scores = dict(zip(METRICS, (float(np.mean(distances**2) * 1e4),
                                    float(distances.max() * 100))))
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
        if not o3d.io.write_point_cloud(str(work / "pointclouds" / f"{row['key']}.ply"), cloud):
            raise RuntimeError("输出写入失败")
        rows.append({"key": row["key"], "dataset": row["dataset"], **scores,
                     **{f"delta_{name}": scores[name] - reference[row["key"]][name]
                        for name in METRICS}})
        print("POINTR", row["key"], scores, flush=True)
    save(work / "evaluation.json", {"rows": rows, "inference_rerun": True,
                                  "bitwise_agreement_required": False})
    write_csv(work / "metrics.csv", rows)
    return "18 个样本的 PoinTr 推理与评估完成；与归档指标的差值见 metrics.csv。"


def run_worker(job, name):
    work = job / name
    report = work / "REPORT_CN.md"
    start = time.perf_counter()
    try:
        with (ROOT / "restore_logs" / f"fast_repro_{name}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if name == "ablation":
                result = ablation(work)
            else:
                result = pointr(work)
        text = result + (f"\n用时：{time.perf_counter() - start:.1f} 秒"
                         f"\n结果目录：{work}\n{name.upper()}_REPRO_PASSED\n")
    except Exception as error:
        traceback.print_exc()
        text = f"{name} 未完成：{error}\n日志：{work / 'run.log'}\n"
    report.write_text(text, encoding="utf-8")
    print(text, flush=True)
    update_report(job)


def update_report(job):
    with (job / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lines = ["# PoinTr 与冻结候选消融重跑", ""]
        for name in ENVIRONMENTS:
            path = job / name / "REPORT_CN.md"
            lines.extend([path.read_text(encoding="utf-8") if path.is_file()
                          else f"{name}：运行中，日志 {job / name / 'run.log'}", ""])
        lines.append("本批次不包含 Qwen/TRELLIS 重新生成和 ComPC 推理。")
        temp = job / "REPORT_CN.md.tmp"
        temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temp.replace(job / "REPORT_CN.md")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=ENVIRONMENTS)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    options = parser.parse_args()
    configure_root(options.root)
    if options.worker:
        run_worker(options.job, options.worker)
        return
    if not PAPER.is_dir() or not REPO.is_dir():
        raise FileNotFoundError("请在数据盘恢复完成的 AutoDL 实例运行")
    for name in ENVIRONMENTS:
        with (ROOT / "restore_logs" / f"fast_repro_{name}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"已有 {name} 复现实验运行中") from None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    job = ROOT / "restore_logs" / f"fast_repro_{stamp}"
    job.mkdir()
    script = job / "fast_repro.py"
    shutil.copyfile(Path(__file__), script)
    for name, environment in ENVIRONMENTS.items():
        work = job / name
        work.mkdir()
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
        if name == "ablation":
            env["CUDA_VISIBLE_DEVICES"] = ""
        python = ROOT / "envs" / environment / "bin/python"
        with (work / "run.log").open("wb") as stream:
            process = subprocess.Popen([str(python), "-u", str(script), "--worker", name,
                                        "--job", str(job), "--root", str(ROOT)], env=env, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        print(f"STARTED {name} PID={process.pid} 日志：{work / 'run.log'}", flush=True)
    update_report(job)
    print(f"结果目录：{job}", flush=True)


if __name__ == "__main__":
    main()
