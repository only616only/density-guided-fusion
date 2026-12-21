#!/usr/bin/env python3
"""Plan, create or verify isolated Python environments for Density-Guided Fusion."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPLAY = HERE.parent / "requirements-replay.txt"
CUDA = {"trellis2": "12.4", "compc": "11.6", "pointr": "11.6"}
# The exported baseline lists predate the two compatibility fixes.
OVERRIDES = {"wheel": "0.45.1", "huggingface-hub": "0.25.2"}
# Both distributions share a namespace. The last one in each pair owns the import.
PAIRS = (("opencv-python", "opencv-python-headless"), ("onnxruntime", "onnxruntime-gpu"))
MARKER = ".dgf-venv.json"


def canonical(name):
    return re.sub("[-_.]+", "-", name).lower()


def pins(name, kind):
    records = {}
    path = HERE / "requirements" / f"{name}.{kind}.txt"
    for line in path.read_text().splitlines():
        item = line.partition("#")[0].strip()
        if not item:
            continue
        package, version = item.split("==")
        key = canonical(package)
        if key in records:
            raise ValueError(f"Duplicate pin for {key} in {path}")
        records[key] = OVERRIDES.get(key, version) if name != "trellis2" else version
    return records


def packages(name):
    constraints = pins(name, "constraints")
    ordinary = pins(name, "ordinary")
    build = pins(name, "build")
    if ordinary.keys() & build.keys():
        raise ValueError(f"Duplicate build and ordinary pins in {name}")
    if name != "trellis2":
        # pip constraints are otherwise impossible to solve against the two
        # compatibility pins that were validated on AutoDL.
        constraints.update(OVERRIDES)
    requested = {**build, **ordinary}
    if any(constraints.get(k) != v for k, v in requested.items()):
        raise ValueError(f"The {name} requirements and constraints disagree")
    runtime = {k: v for k, v in constraints.items()
               if k in ("torch", "torchvision", "torchaudio") or k == "triton" or k.startswith("nvidia-")}
    # Keep both recorded distributions in the plan. OpenCV and ONNX Runtime
    # install into shared namespaces, so install their CPU and GPU variants
    # individually with --no-deps and put the GPU variant last.
    if name != "trellis2":
        for key in (key for pair in PAIRS for key in pair):
            requested[key] = constraints[key]
    return constraints, runtime, requested


def requirements(mapping):
    return [f"{name}=={version}" for name, version in mapping.items()]


def command(args, *, dry=False, capture=False):
    argv = list(map(str, args))
    if not capture:
        print("+", shlex.join(argv), flush=True)
    if dry:
        return ""
    return subprocess.run(argv, check=True, text=True, stdout=subprocess.PIPE if capture else None).stdout


def interpreter(prefix):
    return prefix / "bin/python"


def check_python(python, prefix=None):
    result = command([python, "-I", "-c", "import sys; print(sys.version.split()[0]); print(sys.prefix)"],
                     capture=True).splitlines()
    print(f"Python {result[0]} at {python}")
    if not result[0].startswith("3.10."):
        raise ValueError(f"Use Python 3.10 for the recorded wheels, got {result[0]}")
    if prefix and Path(result[1]).resolve() != prefix.resolve():
        raise ValueError(f"Interpreter reports {result[1]}, expected {prefix}")


def cuda_home(root, name):
    if name == "trellis2":
        return Path(os.environ.get("CUDA_124_HOME", "/usr/local/cuda")).expanduser().resolve()
    return Path(os.environ.get("CUDA_116_HOME", root / "toolchains/cuda-11.6")).expanduser().resolve()


def check_host(root, names):
    if not root.is_dir():
        raise ValueError(f"Project root does not exist: {root}")
    print(f"Free space on project disk: {shutil.disk_usage(root).free/2**30:.2f} GiB")
    if names == ["replay"]:
        return
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("The GPU wheels require Linux x86_64. Use --dry-run to inspect the plan.")
    for tool in ("nvidia-smi", "gcc", "g++", "git"):
        if not shutil.which(tool):
            raise ValueError(f"Missing executable: {tool}")
    cards = command(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                    capture=True).strip()
    if not cards or "No devices" in cards:
        raise ValueError("No visible NVIDIA GPU")
    print(cards)
    for compiler in ("gcc", "g++"):
        print(compiler, command([compiler, "-dumpfullversion"], capture=True).strip())
    for version, path in sorted({(CUDA[n], cuda_home(root, n)) for n in names}):
        nvcc = path / "bin/nvcc"
        if not nvcc.is_file() or not re.search(r"release " + re.escape(version) + r"\b",
                                               command([nvcc, "--version"], capture=True)):
            raise ValueError(f"Expected CUDA {version} at {nvcc}")
        headers = ("cuda_runtime.h", "cublas_v2.h", "cusolverDn.h", "cusparse.h", "nvrtc.h")
        for header in headers:
            if not (path / "include" / header).is_file():
                raise ValueError(f"Missing CUDA development header: {path}/include/{header}")
        if not any((path / folder / "libcudart.so").is_file() for folder in ("lib", "lib64")):
            raise ValueError(f"Missing libcudart.so under {path}/lib or lib64")
        print(f"CUDA {version} at {path}")


def check_prefix(prefix, name, args):
    if prefix.is_symlink():
        raise ValueError(f"Refusing a symlink as an install target: {prefix}")
    if args.verify_only or args.require_prefixes:
        if name == "replay" and args.venv:
            check_python(interpreter(prefix), prefix)
        elif name != "replay" or args.require_prefixes:
            check_python(interpreter(prefix), prefix)
    if args.execute and prefix.exists():
        marker = prefix / MARKER
        if not args.resume or not marker.is_file() or json.loads(marker.read_text()) != identity(prefix, name):
            raise ValueError(f"Prefix exists: {prefix}. Use --verify-only, or --resume for a venv created here.")
        check_python(interpreter(prefix), prefix)


def identity(prefix, name):
    return {"environment": name, "prefix": str(prefix.resolve()), "installer": "density-guided-fusion"}


def verify(name, python, log=None):
    command([python, "-I", "-m", "pip", "check"])
    if name == "replay":
        command([python, "-I", "-c", "import numpy, scipy, open3d, plyfile, PIL; from fpsample import fps_sampling"])
        return
    _, runtime, base = packages(name)
    versions = json.loads(command([python, "-I", "-m", "pip", "list", "--format=json"], capture=True))
    actual = {canonical(r["name"]): r["version"] for r in versions}
    if log:
        (log / "installed.json").write_text(json.dumps(actual, indent=2) + "\n")
    differences = [f"{key} expected {v}, found {actual.get(key)}"
                   for key, v in {**runtime, **base}.items() if actual.get(key) != v]
    if differences:
        raise ValueError("\n".join(differences))
    command([python, "-I", "-c", """
import sys, torch, torchvision
if torch.version.cuda != sys.argv[1] or not torch.cuda.is_available():
    raise RuntimeError("Unexpected CUDA build or no visible GPU")
if sys.argv[1] == "11.6":
    import torchaudio, cv2, onnxruntime
    from huggingface_hub import cached_download
x = torch.ones(8, 8, device="cuda", requires_grad=True)
(x @ x).sum().backward()
torch.testing.assert_close(x.grad, torch.full_like(x, 16.))
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
""", CUDA[name]])


def install_base(name, python, log, dry):
    pip = [python, "-I", "-m", "pip", "install"]
    if name == "replay":
        command(pip + ["-r", REPLAY], dry=dry)
        return
    constraints, runtime, base = packages(name)
    index = "https://download.pytorch.org/whl/cu" + CUDA[name].replace(".", "")
    if name != "trellis2":
        print("Baseline compatibility:", *requirements(OVERRIDES))
    # Request only the PyTorch distributions from its CUDA-specific index.
    # Resolve the CUDA runtime libraries and ordinary packages in the next step.
    torch = {k: v for k, v in runtime.items() if k.startswith("torch")}
    command(pip + ["--index-url", index, "--no-deps", *requirements(torch)], dry=dry)
    shared = {key for pair in PAIRS for key in pair} if name != "trellis2" else set()
    resolved = {**runtime, **{k: v for k, v in base.items() if k not in shared}}
    print(f"{len(resolved)} pins for {name} including the runtime and build tools")
    req, limits = log / "packages.txt", log / "constraints.txt"
    if not dry:
        for dest, data in ((req, resolved), (limits, constraints)):
            dest.write_text("\n".join(requirements(data)) + "\n")
    command(pip + ["-c", limits, "-r", req], dry=dry)
    if shared:
        # Repair only the blank line that hides valid Linux tags in Ninja 1.11.1.1.
        command([python, "-I", HERE / "repair_ninja_metadata.py", log], dry=dry)
        for pair in PAIRS:
            for key in pair:
                command(pip + ["--only-binary=:all:", "--no-deps", "--force-reinstall",
                               f"{key}=={base[key]}"], dry=dry)


def configure(name, prefix, root, args):
    dry = not (args.execute or args.verify_only or args.check)
    python = interpreter(prefix)
    print(f"\n[{name}] {prefix}")
    if args.check:
        if name == "replay":
            print("Replay imports require an existing replay environment. Use --execute to create it.")
        return
    log = None
    if not args.verify_only:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        log = root / "restore_logs" / f"install_{name}_{stamp if not dry else 'TIMESTAMP'}"
        if not dry:
            log.mkdir(parents=True, exist_ok=False)
            print("Install records:", log)
        if not args.resume or not prefix.exists():
            if not dry:
                prefix.mkdir(parents=True, exist_ok=False)
            command([args.python, "-I", "-m", "venv", prefix], dry=dry)
            if not dry:
                check_python(python, prefix)
                (prefix / MARKER).write_text(json.dumps(identity(prefix, name)) + "\n")
        install_base(name, python, log, dry)
    if dry:
        print("Verify pip dependencies, versions and", "CPU imports" if name == "replay" else "GPU runtime")
    else:
        verify(name, python, log)
        print("REPLAY_ENV_READY" if name == "replay" else f"GPU_BASE_PACKAGES_READY {name}", flush=True)
    if args.with_extensions:
        action = "--dry-run" if dry else ("--execute" if args.execute else "--verify-only")
        fetch = ["--fetch"] if args.fetch_extensions and not dry else []
        command(["bash", HERE / "build_extensions.sh", "--root", root, "--env", name,
                 "--cuda-home", cuda_home(root, name), action, *fetch])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.environ.get("POINTCLOUD_COMPLETION_ROOT"))
    parser.add_argument("--env", choices=("replay", *CUDA, "all"), default="all",
                        help="all selects the three GPU environments")
    parser.add_argument("--python", default="python3.10", help="Python 3.10 for new venvs")
    parser.add_argument("--venv", type=Path, help="custom path for the CPU replay venv")
    parser.add_argument("--with-extensions", action="store_true", help="also run the separate CUDA builder")
    parser.add_argument("--fetch-extensions", action="store_true",
                        help="allow the extension builder to fetch pinned sources and special wheels")
    parser.add_argument("--resume", action="store_true", help="reuse only venvs created by this installer")
    parser.add_argument("--require-prefixes", action="store_true", help="also require existing prefixes in --check")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the plan without changes (default)")
    mode.add_argument("--check", action="store_true", help="inspect the host without installing")
    mode.add_argument("--execute", action="store_true", help="create isolated environments and install packages")
    mode.add_argument("--verify-only", "--no-install", action="store_true", help="check existing installations")
    args = parser.parse_args()
    if args.require_prefixes and not (args.execute or args.verify_only or args.dry_run):
        args.check = True
    if args.require_prefixes and not args.check:
        parser.error("--require-prefixes applies to --check")
    if args.resume and not args.execute:
        parser.error("--resume requires --execute")
    if (args.env != "replay" and args.venv) or (args.env == "replay" and args.with_extensions):
        parser.error("--venv applies to replay and --with-extensions applies to GPU environments")
    if args.fetch_extensions and not args.with_extensions:
        parser.error("--fetch-extensions requires --with-extensions")
    if args.check and args.with_extensions:
        parser.error("Use --verify-only --with-extensions to check installed operators")
    dry = not (args.execute or args.verify_only or args.check)
    if not dry and not args.root and not (args.env == "replay" and args.venv):
        parser.error("Set --root or POINTCLOUD_COMPLETION_ROOT")
    root = (args.root or Path.cwd()).expanduser().resolve()
    names = list(CUDA) if args.env == "all" else [args.env]
    targets = {n: args.venv.expanduser().absolute() if args.venv else root / "envs" / n for n in names}
    if not dry:
        check_host(root, names)
        for name, prefix in targets.items():
            check_prefix(prefix, name, args)
        if not args.verify_only and not args.require_prefixes and any(not p.exists() or not args.resume
                                                                     for p in targets.values()):
            check_python(args.python)
    for name, prefix in targets.items():
        configure(name, prefix, root, args)
    if dry:
        print("PLAN_ONLY (no files created or packages installed)")
    elif args.check:
        print("HOST_CHECK_PASSED")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Setup stopped: {exc}")
