#!/usr/bin/env python3
"""Prepare the 18 ComPC inputs and report missing weights without starting inference."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(root):
    paper = root / "paper_results_materials/paper_results_18_objects"
    rows = [row for row in json.loads((paper / "metrics_exact.json").read_text())["records"]
            if row["method"] == "ComPC"]
    assert len(rows) == 18 and len({row["key"] for row in rows}) == 18
    configs = {
        "Redwood": root / "paper_artifacts/compc_official_redwood_reproduced_10scenes_v1/config/redwood_official.yaml",
        "Synthetic": root / "paper_artifacts/compc_official_synthetic_reproduced_10objects_v1/config/synthetic.yaml",
    }
    repo = root / "source/ComPC_official"
    source_files = ("test.py", "complete.py", "process.py", "zero123.py",
                    "guidance/zero123_utils.py")
    for name in source_files:
        if not (repo / name).is_file():
            raise FileNotFoundError(repo / name)
    for dataset, config in configs.items():
        current = repo / "configs" / (dataset.lower() + ".yaml")
        if sha(config) != sha(current):
            raise ValueError(f"论文归档配置与当前源码配置不同：{config}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    work = root / "restore_logs" / f"compc_prepared_{stamp}"
    (work / "configs").mkdir(parents=True)
    for dataset, config in configs.items():
        shutil.copyfile(config, work / "configs" / (dataset.lower() + ".yaml"))
    jobs = []
    for row in rows:
        family = "redwood" if row["dataset"] == "Redwood" else "plyobj"
        source = root / "data/upload" / family / "indata" / (row["scene_id"] + ".ply")
        if sha(source) != row["input_sha256"]:
            raise ValueError(f"论文输入不符：{source}")
        target = work / "fixed_inputs" / row["key"] / "indata" / source.name
        target.parent.mkdir(parents=True)
        shutil.copyfile(source, target)
        config = work / "configs" / (row["dataset"].lower() + ".yaml")
        jobs.append({
            "key": row["key"], "input": str(target),
            "input_sha256": row["input_sha256"], "config": str(config),
            "config_sha256": sha(config), "cwd": str(repo),
            "argv": [str(root / "envs/compc/bin/python"), "-u", str(repo / "test.py"),
                     "--config", str(config), "--workdir", str(work / "workspace" / row["key"]),
                     "--indir", str(work / "fixed_inputs"), "--outdir", str(work / "results"),
                     "--name", row["key"]],
        })
    manifest = {"executed": False, "jobs": jobs,
                "source_sha256": {name: sha(repo / name) for name in source_files}}
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return work


def audit_weights(root):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from environment.download_models import model_plan
    status = []
    plan = model_plan(root / "models", profile="compc")
    for key, repo in plan.items():
        files = repo["files"]
        snapshot = repo["directory"]
        missing = [f for f in files if not (snapshot / f["name"]).is_file()
                   or (snapshot / f["name"]).stat().st_size != f["bytes"]]
        status.append({"repo_id": key, "revision": repo["revision"],
                       "files": files, "missing": [f["name"] for f in missing],
                       "missing_bytes": sum(f["bytes"] for f in missing),
                       "snapshot": str(snapshot), "integrity_check": "file size only"})
    if len(status) != 3:
        raise ValueError("模型清单不含所需的三个仓库")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path(os.environ.get("POINTCLOUD_COMPLETION_ROOT", Path.cwd())))
    args = parser.parse_args()
    root = args.root
    work = prepare(root)
    weights = audit_weights(root)
    (work / "weights.json").write_text(json.dumps(weights, indent=2, ensure_ascii=False) + "\n")
    lines = ["# ComPC 批量运行准备", "", "已冻结 18 份论文输入和两套归档配置，生成运行参数清单。", "",
             "本次仅准备文件，尚未加载模型或启动 ComPC。", ""]
    for repo in weights:
        lines.append(f"- {repo['repo_id']}：缺失或大小不符 {len(repo['missing'])} 项，约 {repo['missing_bytes']/2**30:.2f} GiB")
    background_model = Path(os.environ.get("U2NET_HOME", str(Path.home() / ".u2net"))) / "isnet-general-use.onnx"
    lines.extend(["", f"去背景模型：{background_model}（{'存在，未校验' if background_model.is_file() else '缺失'}）",
                  "", f"运行清单：{work / 'manifest.json'}",
                  "weights.json 只检查现有文件大小，下载后仍需校验哈希和模型加载。",
                  "待权重齐全且首样本验证通过，再按此清单运行。", "", "COMPC_INPUTS_PREPARED"])
    report = "\n".join(lines) + "\n"
    (work / "REPORT_CN.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
