#!/usr/bin/env python3
"""Verify the local generation weights and run Vase 06127 without downloading models."""

import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


ROOT = Path(os.environ.get("POINTCLOUD_COMPLETION_ROOT", Path.cwd())).expanduser().resolve()
HERE = Path(__file__).resolve().parent
# A completed run is imported later by core/run_main_ours.py. Keep its model
# selection and cache path alongside the copied driver, independent of the shell.
SNAPSHOT = (HERE / "model_cache.json").is_file()
BUNDLE = HERE if SNAPSHOT else HERE.parent / "environment"
PACKAGES = BUNDLE if SNAPSHOT else Path(os.environ.get("POINTCLOUD_COMPLETION_PACKAGES", BUNDLE)).expanduser().resolve()
CACHE_DIR = ROOT / "models"
if SNAPSHOT:
    CACHE_DIR = Path(json.loads((HERE / "model_cache.json").read_text(encoding="utf-8"))["directory"])
spec = importlib.util.spec_from_file_location("generation_models", BUNDLE / "download_models.py")
models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(models)
CONTROL = ROOT / "runs/GENPC_LSG_FRESH_OFFICIAL_E2E_20261012_V1_CONTROL"
GENPC = ROOT / "source/ComPC_VD_repro/external/GenPC"
LOGS = ROOT / "restore_logs"
SCENE = "06127"
GIB = 2**30
RESERVE = 17 * GIB  # Archived generate() requires 15 GiB, plus space for this run's outputs.
QWEN = "Qwen/Qwen-Image-Edit-2509"
INT4 = "nunchaku-tech/nunchaku-qwen-image-edit-2509"
TRELLIS = "microsoft/TRELLIS.2-4B"
DECODER = "microsoft/TRELLIS-image-large"
RMBG = "AI-ModelScope/RMBG-2.0"
DINO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
PIPELINE_SHA = "222c359ab1ed9bc6735a640a34f95d47f8681b9bc4aaa101bfb80274676253c6"
TRELLIS_MODELS = {
    "ckpts/ss_flow_img_dit_1_3B_64_bf16",
    "ckpts/shape_dec_next_dc_f16c32_fp16",
    "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16",
    "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16",
    "ckpts/tex_dec_next_dc_f16c32_fp16",
    "ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16",
    "ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16",
}
DECODER_PATH = "ckpts/ss_dec_conv3d_16l8_fp16"


def configure_paths(root, packages, cache_dir=None):
    global ROOT, PACKAGES, CONTROL, GENPC, CACHE_DIR, LOGS
    ROOT = Path(root).expanduser().resolve()
    PACKAGES = Path(packages).expanduser().resolve()
    os.environ["POINTCLOUD_COMPLETION_ROOT"] = str(ROOT)
    CONTROL = ROOT / "runs/GENPC_LSG_FRESH_OFFICIAL_E2E_20261012_V1_CONTROL"
    GENPC = ROOT / "source/ComPC_VD_repro/external/GenPC"
    if not SNAPSHOT:
        CACHE_DIR = Path(cache_dir).expanduser().resolve() if cache_dir else ROOT / "models"
    LOGS = ROOT / "restore_logs"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path):
    file_hash = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024**2), b""):
            file_hash.update(block)
    return file_hash.hexdigest()


def require_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 不匹配 {path}")


def model_plan(packages):
    plan = models.model_plan(CACHE_DIR)
    if set(plan) != {RMBG, DINO, QWEN, INT4, TRELLIS, DECODER}:
        raise ValueError("Generation manifest does not cover the six required repositories")
    # Legacy --packages cross-checks old records without reusing absolute paths.
    if packages != BUNDLE:
        download = read_json(packages / "model_download_plan.json")
        archives = {row["repo_id"]: row for row in download["hf_repositories"]}
        for row in read_json(packages / "model_file_inventory.json"):
            archives[row["repo_directory"].replace("--", "/", 1)] = row
        for rid, entry in plan.items():
            archive = archives[rid]
            revision = archive["revision"].split(";", 1)[0]
            if revision != entry["revision"]:
                raise ValueError(f"Revision differs from the release for {rid}")
            files = {f["name"]: f for f in archive["files"]}
            for item in entry["files"]:
                old = files[item["name"]]
                digest = old.get("sha256") or old.get("blob_sha256")
                if item["bytes"] != old["bytes"] or (digest and digest != item["sha256"]):
                    raise ValueError(f"Legacy manifest mismatch for {rid}/{item['name']}")
    return plan


def present(path, size):
    return path.is_file() and path.stat().st_size == size


def ensure_link(destination, target):
    if destination.exists() or destination.is_symlink():
        if destination.resolve() == target.resolve():
            return
        raise FileExistsError(f"已有目标不同 {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(target)


def restore_models(plan):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HOME=str(CACHE_DIR / "hf_cache"))
    for repo_id, entry in plan.items():
        for item in entry["files"]:
            models.verify_model_file(entry["directory"] / item["name"], item)
        print(f"MODEL_FILES_VERIFIED {repo_id} {entry['revision']}", flush=True)

    quantized = plan[INT4]
    for item in quantized["files"]:
        name = item["name"]
        ensure_link(GENPC / "models/nunchaku-qwen-image-edit-2509" / name,
                    quantized["directory"] / name)


def create_checkout(work):
    code = work / "official_checkout"
    audit = read_json(CONTROL / "audit.json")
    original = CONTROL / "official_checkout"
    # Copy only the archived code, configuration and the selected raw scan.
    for name, expected in audit["official_files"].items():
        if name.startswith("data/") and name != f"data/{SCENE}.ply":
            continue
        source = original / name
        require_hash(source, expected)
        dest = code / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    require_hash(code / f"data/{SCENE}.ply", audit["input_files"][SCENE]["raw_scan"])
    ensure_link(code / "models/TRELLIS.2", GENPC / "models/TRELLIS.2")
    ensure_link(code / "models/nunchaku-qwen-image-edit-2509",
                GENPC / "models/nunchaku-qwen-image-edit-2509")
    return code


def replace_path_literal(path, prefix, old, new):
    data = path.read_bytes()
    old_literal = (prefix + json.dumps(old)).encode()
    if data.count(old_literal) != 1:
        raise ValueError(f"待替换的模型路径未唯一匹配 {path}")
    path.write_bytes(data.replace(old_literal, (prefix + json.dumps(str(new))).encode()))


def bind_local_models(work, code, plan):
    # Resolve repository references to the verified snapshots with an isolated configuration.
    view = work / "trellis2_weights"
    source_config = plan[TRELLIS]["directory"] / "pipeline.json"
    require_hash(source_config, PIPELINE_SHA)
    cfg = read_json(source_config)
    args = cfg["args"]
    expected_decoder = f"{DECODER}/{DECODER_PATH}"
    if (args["models"]["sparse_structure_decoder"] != expected_decoder or
            set(args["models"].values()) - {expected_decoder} != TRELLIS_MODELS or
            args["image_cond_model"]["args"]["model_name"] != DINO or
            args["rembg_model"]["args"]["model_name"] != "briaai/RMBG-2.0"):
        raise ValueError("TRELLIS.2 的配置引用与已核对的清单不同")
    ensure_link(view / "ckpts", plan[TRELLIS]["directory"] / "ckpts")
    ensure_link(view / "decoder", plan[DECODER]["directory"])
    args["models"]["sparse_structure_decoder"] = f"decoder/{DECODER_PATH}"
    args["image_cond_model"]["args"]["model_name"] = str(plan[DINO]["directory"])
    args["rembg_model"]["args"]["model_name"] = str(plan[RMBG]["directory"])
    save_json(view / "pipeline.json", cfg)

    ensure_link(code / "briaai/RMBG-2.0", plan[RMBG]["directory"])
    replace_path_literal(code / "tools/qwen_depth.py", "pipeline_path=", QWEN, plan[QWEN]["directory"])
    replace_path_literal(code / "tools/trells_2.py", "Trellis2ImageTo3DPipeline.from_pretrained(", TRELLIS, view)
    save_json(work / "model_paths.json", {
        repo_id: {"directory": str(item["directory"]), "revision": item["revision"]}
        for repo_id, item in plan.items()
    })


def run_stage(work, stage, role):
    # Reuse the archived stage functions with explicit paths for this experiment.
    # CUDA 11.6 baseline toolchains stay isolated from the CUDA 12.4 pipeline.
    spec = importlib.util.spec_from_file_location("archived_genpc", CONTROL / "run_strict.py")
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)
    os.environ["CUDA_HOME"] = os.environ.get("CUDA_124_HOME", "/usr/local/cuda")
    os.environ["TORCH_EXTENSIONS_DIR"] = str(work / "torch_extensions")
    os.environ["HF_MODULES_CACHE"] = str(work / "hf_modules")
    for variable in ("RMBG_MODEL_PATH", "DINOV3_MODEL_PATH", "DINOV3_LOCAL_WEIGHTS"):
        os.environ.pop(variable, None)
    pipeline.C = work
    pipeline.O = work / "output"
    pipeline.CODE = work / "official_checkout"
    pipeline.INPUTS = work / "inputs"
    if stage == "register":
        pipeline.register(SCENE, role)
    else:
        getattr(pipeline, stage)(SCENE)


def check_space(plan):
    missing = [f"{repo}/{item['name']}" for repo, entry in plan.items() for item in entry["files"]
               if not present(entry["directory"] / item["name"], item["bytes"])]
    if missing:
        raise RuntimeError(
            f"{len(missing)} required files missing or wrong size under {CACHE_DIR}, "
            f"starting with {missing[0]}. Run environment/download_models.py --download "
            "using the same --cache-dir before launching Vase."
        )
    free = shutil.disk_usage(ROOT).free
    if free < RESERVE:
        raise RuntimeError(f"Need {RESERVE / GIB:.2f} GiB for generation, {free / GIB:.2f} GiB available")
    print(f"Generation disk space available: {free / GIB:.2f} GiB", flush=True)


def check_gpu():
    probe = """
import torch
from pytorch3d.ops import sample_farthest_points

if not torch.cuda.is_available():
    raise RuntimeError("trellis2 环境无法使用新卡的 CUDA")
print(f"GPU: {torch.cuda.get_device_name(0)}, compute capability: {torch.cuda.get_device_capability(0)}", flush=True)
points = torch.rand((1, 32, 3), device="cuda")
sampled, indices = sample_farthest_points(points, K=8)
torch.cuda.synchronize()
if indices.shape != (1, 8) or not sampled.isfinite().all().item():
    raise RuntimeError("PyTorch3D GPU 采样结果异常")
print(f"GPU 检查通过，PyTorch {torch.__version__}，CUDA {torch.version.cuda}", flush=True)
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def run(work):
    plan = model_plan(PACKAGES)
    check_space(plan)
    code = create_checkout(work)
    restore_models(plan)
    bind_local_models(work, code, plan)

    (work / "inputs").mkdir()
    (work / "output" / SCENE).mkdir(parents=True)
    steps = [("image", ""), ("generate", "")]
    steps.extend(("register", role) for role in ("source", "43", "44", "45"))
    steps.append(("build", ""))
    for stage, role in steps:
        label = f"{stage}_{role}" if role else stage
        log = work / f"{label}.log"
        print(f"开始 {label}，日志 {log}", flush=True)
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()),
                                     "--work", str(work), "--stage", stage, "--role", role],
                                    stdout=stream, stderr=subprocess.STDOUT, cwd=work)
        if result.returncode:
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 12_000))
                print(stream.read().decode(errors="replace"), flush=True)
            raise RuntimeError(f"{label} 退出码 {result.returncode}，详见 {log}")
    output = work / "output" / SCENE
    evaluation = read_json(output / "evaluation.json")
    delivery = read_json(output / "DELIVERY_READY.json")
    require_hash(Path(delivery["archive"]), delivery["archive_sha256"])
    return output, evaluation["metrics"]["E_GMM"]["eval"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--packages", type=Path, default=PACKAGES,
                        help="optionally compare with a legacy pair of model manifests")
    parser.add_argument("--cache-dir", type=Path, help="same model root as download_models.py (default: ROOT/models)")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--stage", choices=("image", "generate", "register", "build"))
    parser.add_argument("--role", default="")
    options = parser.parse_args()
    configure_paths(options.root, options.packages, options.cache_dir)
    if options.stage:
        run_stage(options.work, options.stage, options.role)
        return 0
    if options.background:
        if not ROOT.is_dir() or not CONTROL.is_dir():
            raise RuntimeError(f"找不到已恢复的项目入口 {CONTROL}")
        for job_dir in sorted(LOGS.glob("vase06127_*"), reverse=True):
            report_path = job_dir / "REPORT_CN.md"
            if report_path.is_file():
                report = report_path.read_text(encoding="utf-8")
                if report.rstrip().endswith("VASE_06127_E2E_PASSED"):
                    print(f"已找到迁移前完成的 Vase 06127 报告 {report_path}\n{report}", end="")
                    return 0
        check_space(model_plan(PACKAGES))
        check_gpu()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        work = LOGS / f"vase06127_{stamp}"
        work.mkdir(parents=True)
        script = work / "run_vase.py"
        shutil.copyfile(Path(__file__), script)
        for name in ("download_models.py", "model_manifest.json"):
            shutil.copyfile(BUNDLE / name, work / name)
        save_json(work / "model_cache.json", {"directory": str(CACHE_DIR)})
        with (work / "run.log").open("wb") as log:
            job = subprocess.Popen([sys.executable, "-u", str(script), "--work", str(work)],
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        print(f"VASE_06127_STARTED PID={job.pid}\n日志 {work / 'run.log'}\n报告 {work / 'REPORT_CN.md'}")
        return 0

    work = options.work
    if work is None or not work.is_dir():
        parser.error("请使用 --background 启动")
    status = "VASE_06127_NEEDS_ATTENTION"
    try:
        with (LOGS / "vase06127.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("同一个样本已有任务正在运行") from None
            output, metrics = run(work)
        report = (f"Vase 06127 完成深度图、图像生成、四份候选、配准和 GMM 融合。\n"
                  f"UCD ×10000 = {metrics['UCD_x10000']:.9f}\n"
                  f"UHD ×100 = {metrics['UHD_x100']:.9f}\n"
                  f"结果 {output}\n")
        status = "VASE_06127_E2E_PASSED"
    except Exception as error:
        traceback.print_exc()
        report = f"Vase 06127 停止。{error}\n完整日志 {work / 'run.log'}\n"
    report += status + "\n"
    (work / "REPORT_CN.md").write_text(report, encoding="utf-8")
    print(report, flush=True)
    return int(status != "VASE_06127_E2E_PASSED")


if __name__ == "__main__":
    raise SystemExit(main())
