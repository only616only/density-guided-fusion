#!/usr/bin/env python3
"""Build or verify the recorded CUDA extensions without touching source trees."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request

HERE = Path(__file__).resolve().parent
INPUTS = json.loads((HERE / "extension_inputs.json").read_text())
UPSTREAM = json.loads((HERE / "upstream_sources.json").read_text())
CUDA_VERSION = {"trellis2": "12.4", "compc": "11.6", "pointr": "11.6"}


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def version(python: Path, dist: str) -> str | None:
    code = "from importlib.metadata import version; import sys; print(version(sys.argv[1]))"
    result = subprocess.run([str(python), "-I", "-c", code, dist], text=True,
                            capture_output=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def env_sources(name: str) -> list[dict]:
    items = list(INPUTS["trellis2"] if name == "trellis2" else INPUTS["baselines"])
    if name == "pointr":
        items.extend(INPUTS["pointr"])
    return items


def upstream_record(name: str, environment: str) -> dict | None:
    found = [item for item in UPSTREAM["sources"]
             if item["name"] == name and environment in item.get("environments", [])]
    return found[0] if found else None


def file_hashes(entry: dict, env_name: str) -> dict[str, str]:
    if entry.get("source_files"):
        return entry["source_files"]
    record = upstream_record(entry["name"], env_name)
    return (record or {}).get("files", {})


def check_files(source: Path, hashes: dict[str, str], label: str) -> None:
    if not hashes:
        raise RuntimeError(f"No source hashes were recorded for {label}")
    errors = []
    for relative, expected in hashes.items():
        parts = PurePosixPath(relative).parts
        if PurePosixPath(relative).is_absolute() or ".." in parts:
            raise RuntimeError(f"Unsafe source manifest path {relative!r} for {label}")
        path = source.joinpath(*parts)
        if not path.is_file():
            errors.append(f"missing {relative}")
        elif sha256(path) != expected:
            errors.append(f"SHA-256 mismatch {relative}")
    if errors:
        raise RuntimeError(f"Source verification failed for {label} at {source}: " + "; ".join(errors[:12]))


def subtree_hash(source: Path) -> str:
    items = []
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if any(part in (".git", "build", "dist", "__pycache__", "_ext") or
               part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.is_file() and not path.is_symlink() and not path.name.endswith(
                (".so", ".pyd", ".o", ".obj", ".a", ".pyc", ".ninja")):
            items.append((relative.as_posix(), sha256(path)))
    payload = "".join(f"{digest}  {name}\n" for name, digest in items)
    return hashlib.sha256(payload.encode()).hexdigest()


def safe_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        raise RuntimeError(f"Build work path already exists: {destination}")
    destination.mkdir(parents=True)
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        if any(part in (".git", "build", "dist", "__pycache__", "_ext") or
               part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.is_symlink():
            target = path.resolve()
            if source.resolve() not in target.parents and target != source.resolve():
                raise RuntimeError(f"Source symlink escapes snapshot: {path} -> {target}")
            if path.is_dir():
                continue
        if path.is_dir():
            destination.joinpath(relative).mkdir(parents=True, exist_ok=True)
        elif path.is_file() and not path.name.endswith((".so", ".pyd", ".o", ".obj", ".a", ".pyc", ".ninja")):
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


def path_candidates(root: Path, entry: dict, env_name: str, sources_dir: Path) -> list[Path]:
    candidates = []
    if entry.get("snapshot"):
        candidates.append(root / entry["snapshot"])
    if entry.get("git"):
        repository_name = entry["git"].rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
        candidates.extend([sources_dir / repository_name, sources_dir / entry["name"]])
        subdir = entry.get("subdir")
        if subdir and subdir != ".":
            candidates.extend([(sources_dir / repository_name / subdir),
                               (sources_dir / entry["name"] / subdir)])
    record = upstream_record(entry["name"], env_name)
    if record and record.get("path"):
        candidates.append(root / record["path"])
    if record and record.get("equivalent_path"):
        candidates.append(root / record["equivalent_path"])
    result = []
    for item in candidates:
        resolved = item.expanduser()
        if resolved not in result:
            result.append(resolved)
    return result


def fetch_git(entry: dict, env_name: str, destination: Path, fetch: bool) -> Path | None:
    record = upstream_record(entry["name"], env_name)
    repo = entry.get("git") or (record or {}).get("repository")
    commit = entry.get("commit") or (record or {}).get("commit")
    if not repo or not commit:
        return None
    if not fetch:
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise RuntimeError(f"Refusing to replace fetched source directory: {destination}")
    destination.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=destination, check=True)
    subprocess.run(["git", "remote", "add", "origin", repo], cwd=destination, check=True)
    try:
        subprocess.run(["git", "fetch", "--quiet", "--depth", "1", "origin", commit],
                       cwd=destination, check=True)
        subprocess.run(["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"],
                       cwd=destination, check=True)
        if (destination / ".gitmodules").is_file():
            subprocess.run(["git", "submodule", "update", "--init", "--recursive", "--depth", "1"],
                           cwd=destination, check=True)
    except Exception:
        shutil.rmtree(destination)
        raise
    subdir = entry.get("subdir") or (record or {}).get("subdirectory")
    return destination / subdir if subdir and subdir != "." else destination


def fetch_wheel(entry: dict, sources_dir: Path, fetch: bool) -> Path | None:
    target = sources_dir / entry["wheel"]
    if target.is_file():
        actual = sha256(target)
        if actual != entry["sha256"]:
            raise RuntimeError(f"Wheel SHA-256 mismatch: {target}")
        return target
    if not fetch:
        return None
    sources_dir.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    if temporary.exists():
        raise RuntimeError(f"Incomplete wheel exists, inspect or remove it manually: {temporary}")
    print(f"Downloading pinned wheel {entry['wheel']}", flush=True)
    try:
        request = urllib.request.Request(entry["url"], headers={"User-Agent": "density-guided-fusion/1"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("xb") as output:
            shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
        actual = sha256(temporary)
        if actual != entry["sha256"]:
            raise RuntimeError(f"Wheel SHA-256 mismatch after download: expected {entry['sha256']}, got {actual}")
        temporary.replace(target)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise
    return target


def source_from_archive(entry: dict, env_name: str, sources_dir: Path, work: Path) -> Path | None:
    archive_name = entry.get("archive")
    if not archive_name:
        return None
    archive = sources_dir / archive_name
    if not archive.is_file():
        return None
    expected_archive = entry.get("archive_sha256")
    if not expected_archive or sha256(archive) != expected_archive:
        raise RuntimeError(f"Source archive SHA-256 mismatch: {archive}")
    prefix = entry.get("archive_prefix", "")
    destination = work / "archive_sources" / entry["name"]
    if destination.exists():
        raise RuntimeError(f"Refusing to replace extracted source: {destination}")
    destination.mkdir(parents=True)
    extracted = []
    try:
        with tarfile.open(archive, "r:gz") as bundle:
            for member in bundle:
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts:
                    raise RuntimeError(f"Unsafe path in {archive.name}: {member.name}")
                if member.issym() or member.islnk() or member.isdev():
                    raise RuntimeError(f"Unexpected link/device in source archive: {member.name}")
                if not member.isfile() or not member.name.startswith(prefix):
                    continue
                relative = member.name[len(prefix):]
                relative_path = PurePosixPath(relative)
                if not relative or relative_path.is_absolute() or ".." in relative_path.parts:
                    raise RuntimeError(f"Unsafe selected path in source archive: {member.name}")
                target = destination.joinpath(*relative_path.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                data = bundle.extractfile(member).read()
                target.write_bytes(data)
                extracted.append(relative)
        check_files(destination, file_hashes(entry, env_name), entry["name"])
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    print(f"Verified source archive {archive.name}: {len(extracted)} files for {entry['name']}")
    return destination


def resolve_source(entry: dict, env_name: str, root: Path, sources_dir: Path,
                   work: Path, fetch: bool) -> Path:
    hashes = file_hashes(entry, env_name)
    for candidate in path_candidates(root, entry, env_name, sources_dir):
        if candidate.is_dir():
            try:
                check_files(candidate, hashes, entry["name"])
                return candidate
            except RuntimeError:
                continue
    archived = source_from_archive(entry, env_name, sources_dir, work)
    if archived:
        return archived
    if entry.get("git") or upstream_record(entry["name"], env_name):
        checkout = fetch_git(entry, env_name, work / "fetched_sources" / entry["name"], fetch)
        if checkout:
            check_files(checkout, hashes, entry["name"])
            return checkout
    expected = ", ".join(map(str, path_candidates(root, entry, env_name, sources_dir)))
    if not fetch and (entry.get("git") or upstream_record(entry["name"], env_name)):
        detail = "; rerun with --execute --fetch to retrieve the recorded commit"
    else:
        detail = "; the required local snapshot or pinned source is unavailable"
    raise RuntimeError(f"Verified source for {entry['name']} not found. Checked: {expected}{detail}")


def cuda_path(root: Path, env_name: str, override: Path | None) -> Path:
    if override:
        return override.expanduser().resolve()
    variable = "CUDA_124_HOME" if env_name == "trellis2" else "CUDA_116_HOME"
    fallback = Path("/usr/local/cuda") if env_name == "trellis2" else root / "toolchains/cuda-11.6"
    return Path(os.environ.get(variable, fallback)).expanduser().resolve()


def setup_environment(root: Path, env_name: str, cuda: Path, work: Path) -> tuple[dict[str, str], str]:
    python = root / "envs" / env_name / "bin/python"
    if not python.is_file():
        raise RuntimeError(f"Missing existing environment: {python}. This builder never creates or replaces a prefix.")
    check = subprocess.run([str(python), "-I", "-c", "import sys,torch; print(sys.version_info[:2]); print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_capability(0) if torch.cuda.is_available() else 'no-gpu')"],
                           capture_output=True, text=True, check=True)
    lines = check.stdout.splitlines()
    expected_torch, expected_cuda = (("2.6.0+cu124", "12.4") if env_name == "trellis2"
                                     else ("1.12.1+cu116", "11.6"))
    if lines[0] != "(3, 10)" or lines[1] != expected_torch or lines[2] != expected_cuda or lines[3] != "True":
        raise RuntimeError(f"Runtime mismatch for {env_name}: {check.stdout.strip()} expected Python 3.10, {expected_torch}, CUDA {expected_cuda}, visible GPU")
    capability = lines[4]
    gpu_arch = capability.strip("()").replace(", ", ".")
    nvcc = cuda / "bin/nvcc"
    if not nvcc.is_file():
        raise RuntimeError(f"Missing CUDA compiler: {nvcc}")
    nvcc_out = subprocess.run([str(nvcc), "--version"], capture_output=True, text=True, check=True).stdout
    if not re.search(r"release " + re.escape(expected_cuda) + r"\b", nvcc_out):
        raise RuntimeError(f"{nvcc} is not CUDA {expected_cuda}: {nvcc_out}")
    cc = os.environ.get("CC", "gcc")
    cxx = os.environ.get("CXX", "g++")
    if not shutil.which(cc) or not shutil.which(cxx):
        raise RuntimeError(f"Both C/C++ compilers are required, got CC={cc}, CXX={cxx}")
    if env_name == "trellis2":
        arch = gpu_arch
    else:
        # CUDA 11.6 does not generate Ada's sm_89 target. The verified PoinTr
        # setup used 8.6 PTX on the recorded RTX 4090.
        if gpu_arch.split(".", 1)[0] not in {"5", "6", "7", "8"}:
            raise RuntimeError(f"CUDA 11.6 cannot target compute capability {gpu_arch}; use a CUDA 12.4-compatible environment")
        arch = "8.6+PTX" if gpu_arch.startswith("8.") and int(gpu_arch.split(".")[1]) >= 6 else gpu_arch
    cc = os.environ.get("CC", "gcc")
    cxx = os.environ.get("CXX", "g++")
    if not shutil.which(cc) or not shutil.which(cxx):
        raise RuntimeError(f"Both C/C++ compilers are required, got CC={cc}, CXX={cxx}")
    cc_version = subprocess.run([cc, "-dumpfullversion"], capture_output=True, text=True, check=True).stdout.strip()
    cxx_version = subprocess.run([cxx, "-dumpfullversion"], capture_output=True, text=True, check=True).stdout.strip()
    maximum_gcc = 11 if env_name != "trellis2" else 13
    for compiler, value in ((cc, cc_version), (cxx, cxx_version)):
        try:
            major = int(value.split(".", 1)[0])
        except ValueError as exc:
            raise RuntimeError(f"Cannot parse {compiler} version {value!r}") from exc
        if major > maximum_gcc:
            raise RuntimeError(f"{compiler} {value} exceeds the reviewed GCC {maximum_gcc} limit for CUDA {expected_cuda}")
    environ = os.environ.copy()
    environ.update({"CUDA_HOME": str(cuda), "CC": cc, "CXX": cxx,
                    "TORCH_CUDA_ARCH_LIST": arch, "FORCE_CUDA": "1",
                    "MAX_JOBS": os.environ.get("MAX_JOBS", "2"),
                    "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
                    "TORCH_EXTENSIONS_DIR": str(work / "torch_extensions")})
    environ["PATH"] = os.pathsep.join([str(python.parent), str(cuda / "bin"), environ.get("PATH", "")])
    if env_name != "trellis2":
        lib = cuda / "lib64"
        if not lib.exists():
            lib = cuda / "lib"
        environ["LIBRARY_PATH"] = os.pathsep.join([str(lib), environ.get("LIBRARY_PATH", "")])
    return environ, arch


def preflight(env_name: str, entries: list[dict], root: Path, sources_dir: Path,
              work: Path, fetch: bool, verify_only: bool) -> dict[str, Path | None]:
    python = root / "envs" / env_name / "bin/python"
    resolved: dict[str, Path | None] = {}
    for entry in entries:
        installed = version(python, entry["name"])
        ready = installed == entry["version"] and entry_ready(python, entry)
        if entry.get("wheel"):
            wheel = None if ready or verify_only else fetch_wheel(entry, sources_dir, fetch)
            resolved[entry["name"]] = wheel
            if ready:
                print(f"REUSE {entry['name']} {installed}")
            elif verify_only:
                print(f"VERIFY {entry['name']} {installed or 'missing'}")
            else:
                print(f"{'READY' if wheel else 'NEEDS WHEEL'} {entry['name']} {entry['wheel']}")
        else:
            package = entry["name"]
            if ready:
                resolved[package] = None
                continue
            if verify_only:
                resolved[package] = None
                continue
            try:
                source = resolve_source(entry, env_name, root, sources_dir, work, fetch)
                resolved[package] = source
                print(f"READY {package} source={source}")
            except RuntimeError:
                raise
    return resolved


def entry_ready(python: Path, entry: dict) -> bool:
    """Check existing imports without triggering KNN_CUDA's JIT loader."""
    if not entry["modules"]:
        return True
    for module in entry["modules"]:
        if module == "knn_cuda":
            code = "import importlib.util,pathlib,sys; s=importlib.util.find_spec('knn_cuda'); assert s and s.submodule_search_locations; p=pathlib.Path(next(iter(s.submodule_search_locations))); assert list(p.glob('csrc/_ext/knn/*.so'))"
        else:
            code = "import importlib,sys; importlib.import_module(sys.argv[1])"
        result = subprocess.run([str(python), "-I", "-c", code, module], text=True,
                                capture_output=True, check=False)
        if result.returncode:
            return False
    return True


def module_probe(python: Path, entries: list[dict], env: dict[str, str], *, verify_only: bool,
                 allow_import: bool = True) -> list[dict]:
    records = []
    for entry in entries:
        package = entry["name"]
        installed = version(python, package)
        if installed != entry["version"]:
            raise RuntimeError(f"{package} version mismatch: expected {entry['version']}, found {installed}")
        for module in entry["modules"]:
            if not allow_import:
                raise RuntimeError(f"No import module recorded for {package}")
            if module == "knn_cuda" and verify_only:
                check = """
import importlib.util, pathlib
spec=importlib.util.find_spec('knn_cuda')
assert spec and spec.submodule_search_locations
root=pathlib.Path(next(iter(spec.submodule_search_locations)))
matches=list(root.glob('csrc/_ext/knn/*.so'))
assert matches, 'KNN_CUDA has no prebuilt import-time extension. Execute the builder to compile it.'
print(matches[0])
"""
                result = subprocess.run([str(python), "-I", "-c", check], cwd=HERE,
                                        env=env, capture_output=True, text=True)
                if result.returncode:
                    raise RuntimeError(f"KNN_CUDA verify-only check failed: {result.stderr.strip()}")
                binary = Path(result.stdout.strip().splitlines()[-1]).resolve()
                records.append({"package": package, "module": module, "binary": str(binary),
                                "sha256": sha256(binary), "check": "existing binary present; import skipped to avoid JIT build"})
                print(f"OK {package} {installed} {module} prebuilt={binary}")
                continue
            code = "import importlib,sys,pathlib; m=importlib.import_module(sys.argv[1]); p=getattr(m,'__file__',None); print(pathlib.Path(p).resolve() if p else 'namespace')"
            result = subprocess.run([str(python), "-I", "-c", code, module], cwd=HERE,
                                    env=env, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"Import failed for {package} ({module}): {result.stderr.strip()[-4000:]}")
            where = result.stdout.strip().splitlines()[-1]
            if where != "namespace":
                path = Path(where).resolve()
                if python.parent.parent.resolve() not in path.parents:
                    raise RuntimeError(f"{module} resolved outside its isolated Python prefix: {path}")
                if path.suffix == ".so" and path.is_file():
                    digest = sha256(path)
                else:
                    digest = None
                records.append({"package": package, "version": installed, "module": module,
                                "path": str(path), "sha256": digest})
            else:
                records.append({"package": package, "version": installed, "module": module,
                                "path": where})
            print(f"OK {package} {installed} {module} -> {where}")
    return records


def build_entry(entry: dict, source: Path, python: Path, env: dict[str, str], env_name: str,
                work: Path, receipt: list[dict]) -> None:
    package, expected = entry["name"], entry["version"]
    if source.is_file():
        if sha256(source) != entry["sha256"]:
            raise RuntimeError(f"Pinned wheel hash mismatch for {source}")
        wheel = source
    else:
        clean = work / "source" / package
        safe_copy(source, clean)
        # The Ada baseline toolchain builds the original PointNet2 ops after a
        # one-line setup.py change that lets the externally selected 8.6+PTX
        # architecture through. The recovered CUDA kernels are unchanged.
        patch = None
        if package == "pointnet2_ops":
            setup = clean / "setup.py"
            original = setup.read_text()
            old = 'os.environ["TORCH_CUDA_ARCH_LIST"] = "3.7+PTX;5.0;6.0;6.1;6.2;7.0;7.5"'
            new = 'os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "3.7+PTX;5.0;6.0;6.1;6.2;7.0;7.5")'
            if original.count(old) != 1:
                raise RuntimeError("PointNet2 setup.py architecture assignment differs from the recorded build adjustment")
            setup.write_text(original.replace(old, new))
            patch = {"file": "setup.py", "change": "replace architecture assignment with setdefault",
                     "before_sha256": hashlib.sha256(original.encode()).hexdigest(),
                     "after_sha256": sha256(setup)}
        if package == "nvdiffrast" and env_name in ("compc", "pointr"):
            ops = clean / "nvdiffrast" / "torch" / "ops.py"
            original = ops.read_text()
            old = "os.environ['TORCH_CUDA_ARCH_LIST'] = ''"
            new = "os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '')"
            if original.count(old) != 1:
                raise RuntimeError("nvdiffrast JIT architecture assignment differs from the recorded build adjustment")
            ops.write_text(original.replace(old, new))
            patch = {"file": "nvdiffrast/torch/ops.py",
                     "change": "preserve externally selected CUDA architecture for JIT compilation",
                     "before_sha256": hashlib.sha256(original.encode()).hexdigest(),
                     "after_sha256": sha256(ops)} if patch is None else {**patch, "additional": {
                         "file": "nvdiffrast/torch/ops.py",
                         "change": "preserve externally selected CUDA architecture for JIT compilation",
                         "before_sha256": hashlib.sha256(original.encode()).hexdigest(),
                         "after_sha256": sha256(ops)}}
        # This package writes a user autotune cache while executing setup.py.
        env["HOME"] = str(work / "build_home")
        out = work / "wheels" / package
        out.mkdir(parents=True, exist_ok=True)
        log = work / "build_logs" / f"{package}.build.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        command = [str(python), "-I", "-m", "pip", "wheel", "--no-deps",
                   "--no-build-isolation", "--wheel-dir", str(out), "."]
        print("+", " ".join(map(str, command)), flush=True)
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=clean, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            tail = log.read_text(errors="replace").splitlines()[-50:]
            raise RuntimeError(f"Build failed for {package}. Log: {log}\n" + "\n".join(tail))
        found = list(out.glob("*.whl"))
        if len(found) != 1:
            raise RuntimeError(f"Expected one wheel for {package}, found {[p.name for p in found]}")
        wheel = found[0]
    actual_hash = sha256(wheel)
    install_log = work / "build_logs" / f"{package}.install.log"
    install_log.parent.mkdir(parents=True, exist_ok=True)
    command = [str(python), "-I", "-m", "pip", "install", "--no-index", "--no-deps",
               "--force-reinstall", str(wheel)]
    print("+", " ".join(map(str, command)), flush=True)
    with install_log.open("w") as stream:
        result = subprocess.run(command, cwd=work, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        tail = install_log.read_text(errors="replace").splitlines()[-35:]
        raise RuntimeError(f"Install failed for {package}. Log: {install_log}\n" + "\n".join(tail))
    actual_version = version(python, package)
    if actual_version != expected:
        raise RuntimeError(f"Installed wrong {package} version: expected {expected}, got {actual_version}")
    receipt.append({"package": package, "version": actual_version, "input": str(source),
                    "built_wheel": str(wheel), "wheel_sha256": actual_hash,
                    "build_log": str(work / "build_logs" / f"{package}.build.log") if not source.is_file() else None,
                    "build_adjustment": patch if not source.is_file() else None})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("trellis2", "compc", "pointr"), required=True)
    parser.add_argument("--root", type=Path,
                        default=Path(os.environ.get("POINTCLOUD_COMPLETION_ROOT", Path.cwd())))
    parser.add_argument("--cuda-home", type=Path)
    parser.add_argument("--sources-dir", type=Path,
                        help="optional cache for pinned sources and wheels; default ROOT/extension_inputs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="build and install extensions")
    mode.add_argument("--verify-only", action="store_true", help="check recorded versions/imports without installing")
    mode.add_argument("--dry-run", action="store_true", help="print build plan only (default)")
    parser.add_argument("--fetch", action="store_true",
                        help="with --execute, download missing pinned Git snapshots or wheels")
    args = parser.parse_args()
    if args.fetch and not args.execute:
        parser.error("--fetch requires --execute")

    root = args.root.expanduser().resolve()
    prefix = root / "envs" / args.env
    python = prefix / "bin/python"
    sources_dir = (args.sources_dir or root / "extension_inputs").expanduser().resolve()
    entries = env_sources(args.env)
    steps = [f"{i}. {item['name']} {item['version']}" for i, item in enumerate(entries, 1)]
    print(f"Environment: {args.env}")
    print(f"Project root: {root}")
    print(f"Python prefix: {prefix}")
    print(f"Source and wheel cache: {sources_dir}")
    print("Recorded extension order:")
    print("\n".join("  " + line for line in steps))
    if not args.execute and not args.verify_only:
        print("This is a read-only plan. No CUDA check, source write, network, install or model download was run.")
        print("Use --execute for local inputs, or --execute --fetch to retrieve missing pinned Git sources/wheels.")
        print("EXTENSION_BUILD_DRY_RUN_READY")
        return 0

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("CUDA extensions require Linux x86_64")
    if not python.is_file():
        raise RuntimeError(f"Missing existing Python prefix: {python}. Create it with environment/install.py first.")
    cuda = cuda_path(root, args.env, args.cuda_home)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    work = root / "restore_logs" / f"extension_build_{args.env}_{stamp}"
    work.mkdir(parents=True, exist_ok=False)
    try:
        env, architecture = setup_environment(root, args.env, cuda, work)
        print(f"CUDA home: {cuda}")
        print(f"TORCH_CUDA_ARCH_LIST: {architecture}")
        print("Runtime and compiler versions verified")
        resolved = preflight(args.env, entries, root, sources_dir, work, args.fetch, args.verify_only)
        if args.verify_only:
            result = module_probe(python, entries, env, verify_only=True)
            subprocess.run([str(python), "-I", "-m", "pip", "check"], env=env, check=True)
            report = {"environment": args.env, "mode": "verify-only", "cuda_home": str(cuda),
                      "torch_cuda_arch_list": architecture, "modules": result,
                      "scope": "Version and import checks only; no extension was rebuilt or model loaded."}
            (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(f"Report: {work / 'report.json'}")
            print("EXTENSIONS_VERIFIED")
            return 0

        installed = []
        for entry in entries:
            package = entry["name"]
            input_path = resolved[package]
            if input_path is not None:
                build_entry(entry, input_path, python, env, args.env, work, installed)
            elif version(python, package) != entry["version"] or not entry_ready(python, entry):
                raise RuntimeError(f"Cannot reuse or build {package}: exact version/module is missing and no input was resolved")
        modules = module_probe(python, entries, env, verify_only=False)
        # nvdiffrast builds its CUDA module lazily when a CUDA context is
        # requested. This initializes the backend without allocating a scene
        # or running any model. The legacy package uses the same JIT path.
        if any(item["name"] == "nvdiffrast" for item in entries):
            code = "import nvdiffrast.torch as dr; c=dr.RasterizeCudaContext(device=0); print(type(c).__name__)"
            result = subprocess.run([str(python), "-I", "-c", code], cwd=work, env=env,
                                    capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError("nvdiffrast CUDA context/JIT build failed: " + result.stderr.strip()[-4000:])
            modules.append({"package": "nvdiffrast", "module": "RasterizeCudaContext",
                            "check": "CUDA JIT backend initialized", "output": result.stdout.strip()})
            print("OK nvdiffrast CUDA context/JIT backend initialized")
        subprocess.run([str(python), "-I", "-m", "pip", "check"], env=env, check=True)
        report = {"environment": args.env, "mode": "execute", "cuda_home": str(cuda),
                  "torch_cuda_arch_list": architecture, "built_or_installed": installed,
                  "modules": modules,
                  "scope": "Recorded package versions and imports passed. No model weights or complete pipeline were run."}
        (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"Report: {work / 'report.json'}")
        print("EXTENSION_BUILD_AND_IMPORTS_READY")
        return 0
    except Exception as exc:
        (work / "failure.json").write_text(json.dumps({"environment": args.env, "error": repr(exc)}, indent=2) + "\n")
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
