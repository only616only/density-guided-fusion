#!/usr/bin/env python3
"""Recompute the saved paper results and summarize the model file audit."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import traceback

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "4")

import numpy as np
import open3d as o3d
from fpsample import fps_sampling
from scipy.spatial import cKDTree
from scipy.special import logsumexp


ROOT = Path(os.environ.get("POINTCLOUD_COMPLETION_ROOT", Path.cwd())).expanduser().resolve()
ARCHIVE = Path("paper_results_materials/paper_results_18_objects")
METRICS = ("UCD_x10000", "UHD_x100")
PRIMARY_REPOS = {
    "Qwen/Qwen-Image-Edit-2509",
    "microsoft/TRELLIS.2-4B",
    "microsoft/TRELLIS-image-large",
    "nunchaku-tech/nunchaku-qwen-image-edit-2509",
    "AI-ModelScope/RMBG-2.0",
    "facebook/dinov3-vitl16-pretrain-lvd1689m",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_hash(path, expected):
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 不符：{path}")


def xyz(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    points = np.asarray(o3d.io.read_point_cloud(str(path)).points).copy()
    if not len(points) or not np.isfinite(points).all():
        raise ValueError(f"点云为空或含非有限坐标：{path}")
    return points


def metrics(query, output):
    distance = cKDTree(output).query(query, eps=0, workers=4)[0]
    return dict(zip(METRICS, (float(np.mean(distance**2) * 1e4), float(distance.max() * 100))))


def compare(actual, expected, label):
    deviations = {
        key: {"recomputed": actual[key], "archived": expected[key]}
        for key in METRICS
        if not np.isclose(actual[key], expected[key], rtol=1e-8, atol=1e-9)
    }
    if deviations:
        raise ValueError(f"{label} 指标偏差：{deviations}")


def replay_main(root, paper, output):
    reference = load(paper / "metrics_exact.json")
    rows = reference["records"]
    expected = {(scene["key"], method) for scenes in reference["scene_order"].values()
                for scene in scenes for method in reference["methods"]}
    if len(rows) != 72 or {(r["key"], r["method"]) for r in rows} != expected:
        raise ValueError("主表记录不齐，预期 18 个样本 × 4 种方法")
    inputs = {}
    results = []
    for row in rows:
        item = {"sample": row["key"], "method": row["method"]}
        try:
            data_set = {"Redwood": "redwood", "Synthetic": "plyobj"}[row["dataset"]]
            path = root / "data/upload" / data_set / "indata" / (row["scene_id"] + ".ply")
            key = (path, row["input_sha256"])
            if key not in inputs:
                check_hash(path, row["input_sha256"])
                inputs[key] = xyz(path)
            path = paper / row["archive_path"]
            check_hash(path, row["output_sha256"])
            predicted = xyz(path)
            if len(predicted) != row["archived_point_count"]:
                raise ValueError(f"归档点数不符：{path}")
            if row["requires_fps_for_fixed_size_evaluation"]:
                indices = fps_sampling(np.ascontiguousarray(predicted, dtype=np.float32), 16384, start_idx=0)
                predicted = predicted[indices]
            if len(predicted) != 16384:
                raise ValueError(f"评估点数不为 16384：{path}")
            item["metrics"] = metrics(inputs[key], predicted)
            compare(item["metrics"], row, f"{row['key']}/{row['method']}")
        except Exception as error:
            item["error"] = str(error)
        results.append(item)
    (output / "main_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    errors = [r for r in results if "error" in r]
    return len(results) - len(errors), errors


def density(points, model, prefix):
    terms = []
    for weight, mean, cholesky in zip(
        model[f"{prefix}_weights_"], model[f"{prefix}_means_"], model[f"{prefix}_precisions_cholesky_"]
    ):
        delta = points @ cholesky - mean @ cholesky
        terms.append(np.log(weight) + np.log(np.diag(cholesky)).sum()
                     - 0.5 * (3 * np.log(2 * np.pi) + (delta * delta).sum(axis=1)))
    return logsumexp(np.stack(terms, axis=1), axis=1)


def replay_ogre(paper, output):
    artifacts = paper / "ablation/Ogre_20261021/artifacts"
    frozen = artifacts / "frozen_inputs"
    reference = load(artifacts / "evaluation.json")
    source = reference["source"]
    for filename, digest in source["frozen_hashes"].items():
        check_hash(frozen / filename, digest)
    with np.load(frozen / "source.npz") as arrays:
        observed, candidates = arrays["source_pcd_xyz"], arrays["target_pcd_xyz"]
    with np.load(frozen / "spatial_models.npz") as model:
        normalized = (candidates - model["center"]) / model["scale"]
        ratio = density(normalized, model, "shape") - density(normalized, model, "observed")
    with np.load(frozen / "gate_fields.npz") as gate:
        np.testing.assert_allclose(ratio, gate["ratio"], rtol=1e-9, atol=1e-7)
        np.testing.assert_array_equal(ratio > 0, gate["mask"])
    accepted = np.flatnonzero(ratio > 0)
    if len(accepted) != source["accepted_count"]:
        raise ValueError("Ogre 接纳点数不符")
    queryfile = paper / "inputs/Synthetic/ogre.ply"
    check_hash(queryfile, source["canonical_query_sha256"])
    query = xyz(queryfile)
    results = []
    for row in reference["results"]:
        group = row["group"]
        if group == "C_GMM":
            chosen = accepted
        elif group == "A_ALL":
            chosen = np.arange(len(candidates))
        else:
            rng = np.random.default_rng(row["seed"])
            chosen = np.sort(rng.choice(len(candidates), size=len(accepted), replace=False))
        with np.load(artifacts / f"{group}_indices.npz") as indices:
            np.testing.assert_array_equal(chosen, indices["accepted_candidate_indices"], err_msg=group)
            native = np.concatenate((observed, candidates[chosen]))
            evaluated = native[indices["evaluation_indices"]]
        for suffix, points in (("native", native), ("eval", evaluated)):
            path = artifacts / f"{group}_{suffix}.ply"
            check_hash(path, row[f"{suffix}_sha256"])
            np.testing.assert_array_equal(points, xyz(path), err_msg=f"{group}/{suffix}")
        observed_metrics = metrics(observed, evaluated)
        canonical_metrics = metrics(query, evaluated)
        compare(observed_metrics, row["eval_metrics"], group)
        compare(canonical_metrics, row["canonical_query_metrics"], group)
        results.append({"group": group, "observed_metrics": observed_metrics,
                        "canonical_query_metrics": canonical_metrics})
    if len(results) != 7:
        raise ValueError("Ogre 消融预期 7 组")
    (output / "ogre_replay.json").write_text(json.dumps(results, indent=2) + "\n")
    return len(candidates), len(accepted)


def model_gaps(root, output):
    manifest_path = Path(__file__).resolve().parents[1] / "environment/model_manifest.json"
    manifest = load(manifest_path)
    rows = []
    lines = []
    for repo in manifest["repositories"]:
        if repo["repo_id"] not in PRIMARY_REPOS:
            continue
        if repo["provider"] == "Hugging Face":
            snapshot = (root / "models/hf_cache/hub" /
                        ("models--" + repo["repo_id"].replace("/", "--")) /
                        "snapshots" / repo["revision"])
        else:
            snapshot = (root / "models/modelscope_cache/models" /
                        repo["repo_id"].replace("/", "--") / "snapshots" / repo["revision"])
        required = [item for item in repo["files"]
                    if item.get("generation") and not item.get("archive_only")]
        missing = [item["name"] for item in required
                   if not (snapshot / item["name"]).is_file()
                   or (snapshot / item["name"]).stat().st_size != item["bytes"]]
        missing_bytes = sum(item["bytes"] for item in required if item["name"] in missing)
        rows.append({"repository": repo["repo_id"], "revision": repo["revision"],
                     "required_files": len(required), "missing_or_wrong_size": missing,
                     "missing_bytes": missing_bytes, "snapshot": str(snapshot)})
        lines.append(f"- {repo['repo_id']} 缺失或大小不符 {len(missing)} 项，"
                     f"约 {missing_bytes / 2**30:.2f} GiB")
    (output / "model_audit.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    lines.append(f"- 项目盘可用空间 {shutil.disk_usage(root).free / 2**30:.1f} GiB")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    root = parser.parse_args().root.resolve()
    paper = root / ARCHIVE
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = root / "restore_logs" / f"paper_replay_{stamp}"
    output.mkdir(parents=True)
    lines = ["# AutoDL 论文结果回放", "", f"报告目录 `{output}`", ""]
    failed = False

    try:
        print("重算 18 个样本的主表指标", flush=True)
        passed, errors = replay_main(root, paper, output)
        failed |= bool(errors)
        lines.append(f"- 主表 UCD/UHD 通过 {passed}/72 项（8 项重新执行 FPS）")
        lines.extend(f"  - {row['sample']}/{row['method']} {row['error']}" for row in errors)
    except Exception as error:
        failed = True
        lines.append(f"- 主表重算失败：{error}")
        (output / "main_error.log").write_text(traceback.format_exc())

    try:
        print("回放 Ogre 冻结筛选", flush=True)
        candidates, accepted = replay_ogre(paper, output)
        lines.append(f"- Ogre 7 组消融通过。GMM 在 {candidates:,} 个候选中接纳 {accepted:,} 个点。"
                     "已核对索引、点坐标和指标。")
    except Exception as error:
        failed = True
        lines.append(f"- Ogre 回放失败：{error}")
        (output / "ogre_error.log").write_text(traceback.format_exc())

    lines.extend(["", "Vase 06127 模型文件清单（沿用环境收尾时的审计）", ""])
    try:
        lines.extend(model_gaps(root, output))
    except Exception as error:
        failed = True
        lines.append(f"- 读取模型审计失败：{error}")
        (output / "audit_error.log").write_text(traceback.format_exc())
    lines.extend(["", "回放范围为保存输出、原输入及冻结候选。权重加载和单样本重新生成待验证。"])
    report = "\n".join(lines) + "\n"
    report_path = output / "REPORT_CN.md"
    report_path.write_text(report, encoding="utf-8")
    print(report, end="", flush=True)
    print("PAPER_REPLAY_NEEDS_ATTENTION" if failed else "PAPER_REPLAY_PASSED", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
