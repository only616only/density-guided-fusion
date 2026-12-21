#!/usr/bin/env python3
"""Plan, download or verify the exact files used by the generation pipeline."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "model_manifest.json"
GIB = 2**30


def model_plan(cache_dir, manifest=MANIFEST, profile="generation", only=()):
    """Return the requested model cohort in the layout used by the experiment drivers."""
    data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if data["schema_version"] != 2 or profile not in ("generation", "compc", "inventory"):
        raise ValueError("Expected model manifest v2 and profile generation, compc or inventory")
    cache_dir = Path(cache_dir).expanduser().resolve()
    only = set(only)
    plan = {}
    for repo in data["repositories"]:
        rid, revision, provider = repo["repo_id"], repo["revision"], repo["provider"]
        if only and rid not in only:
            continue
        if rid in plan or not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", rid):
            raise ValueError(f"Invalid or repeated repository ID {rid!r}")
        slug = rid.replace("/", "--")
        if provider == "Hugging Face" and re.fullmatch(r"[a-f0-9]{40}", revision):
            root = cache_dir / "hf_cache/hub" / ("models--" + slug)
        elif provider == "ModelScope" and revision == "master":
            root = cache_dir / "modelscope_cache/models" / slug
        else:
            raise ValueError(f"Unsupported provider or revision for {rid}")
        if sum(f["bytes"] for f in repo["files"]) != repo["total_bytes"]:
            raise ValueError(f"Inconsistent inventory size for {rid}")
        files = {}
        for item in repo["files"]:
            if item.get("archive_only") or (profile != "inventory" and not item.get(profile, False)):
                continue
            name = item["name"]
            if (not name or Path(name).is_absolute() or ".." in Path(name).parts
                    or Path(name).as_posix() != name or "\\" in name or name in files):
                raise ValueError(f"Invalid path in {rid}: {name!r}")
            sha = item.get("sha256")
            if sha or provider == "ModelScope":
                valid = re.fullmatch(r"[a-f0-9]{64}", sha or "")
            else:
                valid = re.fullmatch(r"[a-f0-9]{40}", item.get("git_blob_sha1", ""))
            if not valid or item["bytes"] < 0:
                raise ValueError(f"Incomplete file metadata for {rid}/{name}")
            files[name] = item
        if files:
            plan[rid] = dict(provider=provider, revision=revision,
                             directory=root / "snapshots" / revision, files=list(files.values()))
    if only - plan.keys():
        missing = ", ".join(sorted(only - plan.keys()))
        raise ValueError(f"Unknown or unavailable for profile {profile}: {missing}")
    if not plan:
        raise ValueError("The model selection is empty")
    return plan


def verify_model_file(path, item):
    if not path.is_file():
        raise FileNotFoundError(f"Missing file {path}")
    size = path.stat().st_size
    if size != item["bytes"]:
        raise ValueError(f"Size mismatch for {path} (expected {item['bytes']}, found {size})")
    if item.get("sha256"):
        digest, expected = hashlib.sha256(), item["sha256"]
    else:
        # Small HF files are stored under the Git blob ID, not the raw file hash.
        digest = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
        expected = item["git_blob_sha1"]
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path} (expected {expected})")


def fetch_file(cache_dir, rid, repo, item, mirror):
    """Fetch one missing file. Never replace an existing snapshot or broken symlink."""
    name = item["name"]
    path = repo["directory"] / name
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Inspect the existing entry before retrying: {path}")
    print(f"  Downloading {name} ({item['bytes'] / GIB:.3f} GiB)", flush=True)
    if repo["provider"] == "ModelScope":
        from modelscope.hub.file_download import model_file_download

        source = Path(model_file_download(
            model_id=rid, file_path=name, revision="master",
            cache_dir=str(cache_dir / "modelscope_downloads"),
        )).resolve()
        verify_model_file(source, item)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(os.path.relpath(source, path.parent))
    elif mirror and item.get("sha256"):
        from modelscope.hub.file_download import model_file_download

        # The optional mirror is used only for files pinned by a SHA-256 digest.
        source = Path(model_file_download(
            model_id=rid, file_path=name, revision="master",
            cache_dir=str(cache_dir / "modelscope_downloads"),
        )).resolve()
        verify_model_file(source, item)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(os.path.relpath(source, path.parent))
    else:
        from huggingface_hub import hf_hub_download

        endpoint = os.environ.get("VASE_HF_ENDPOINT") or os.environ.get("HF_ENDPOINT")
        endpoint = (endpoint or "https://huggingface.co").rstrip("/")
        result = hf_hub_download(
            repo_id=rid, filename=name, revision=repo["revision"],
            cache_dir=str(cache_dir / "hf_cache/hub"), endpoint=endpoint,
            token=None if endpoint == "https://huggingface.co" else False,
        )
        if not path.samefile(result):
            raise RuntimeError(f"Unexpected Hugging Face cache path for {rid}/{name}")
        verify_model_file(path, item)


def check_space(cache_dir, plan):
    missing = sum(f["bytes"] for r in plan.values() for f in r["files"]
                  if not (r["directory"] / f["name"]).exists())
    anchor = cache_dir
    while not anchor.exists():
        anchor = anchor.parent
    free = shutil.disk_usage(anchor).free
    print(f"Missing files require {missing / GIB:.2f} GiB, free space {free / GIB:.2f} GiB")
    if free < missing:
        raise OSError("Insufficient free space for the selected model files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--repo-root", type=Path, default=os.environ.get("POINTCLOUD_COMPLETION_ROOT", "."))
    parser.add_argument("--cache-dir", type=Path, help="shared model root (default: REPO_ROOT/models)")
    parser.add_argument("--profile", choices=("generation", "compc", "inventory"), default="generation",
                        help="generation for Vase/Ours, compc for ComPC weights, inventory for all upstream files")
    parser.add_argument("--only", action="append", default=[], metavar="REPO_ID", help="repeat to select multiple repos")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="preview without writing or connecting (default)")
    mode.add_argument("--verify-only", action="store_true", help="check the local cache offline")
    mode.add_argument("--download", action="store_true", help="fetch missing files and verify the selection")
    parser.add_argument("--modelscope-mirror", action="store_true",
                        help="fetch SHA-256-pinned HF files from ModelScope at master, then check their hashes")
    parser.add_argument("--report", type=Path, help="optional JSON report for --verify-only or --download")
    args = parser.parse_args()
    preview = not (args.verify_only or args.download)
    if preview and args.report:
        parser.error("--dry-run writes no files. Use --report only for verification or download.")
    if args.modelscope_mirror and not args.download:
        parser.error("--modelscope-mirror requires --download")
    root = args.repo_root.expanduser().resolve()
    cache = (args.cache_dir or root / "models").expanduser().resolve()
    plan = model_plan(cache, args.manifest, args.profile, args.only)
    files = [f for r in plan.values() for f in r["files"]]
    total = sum(f["bytes"] for f in files)
    print(f"{args.profile}: {len(plan)} repositories, {len(files)} files, {total / GIB:.2f} GiB")
    if args.download:
        check_space(cache, plan)
        os.environ.setdefault("HF_XET_CACHE", str(cache / "hf_cache/xet"))
        os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
    report = {"profile": args.profile, "cache_dir": str(cache), "bytes": total,
              "modelscope_mirror": args.modelscope_mirror, "repositories": []}
    for rid, entry in plan.items():
        size = sum(f["bytes"] for f in entry["files"])
        print(f"{entry['provider']} {rid} @ {entry['revision']} "
              f"({len(entry['files'])} files, {size / GIB:.2f} GiB)\n  {entry['directory']}", flush=True)
        if preview:
            continue
        errors = []
        for item in entry["files"]:
            path = entry["directory"] / item["name"]
            try:
                if args.download and not path.is_file():
                    fetch_file(cache, rid, entry, item, args.modelscope_mirror)
                else:
                    verify_model_file(path, item)
            except Exception as exc:
                # Do not persist signed URLs or credentials from a provider exception.
                message = (str(exc) if isinstance(exc, (ValueError, FileNotFoundError, FileExistsError))
                           and "://" not in str(exc) else f"{type(exc).__name__} handling {rid}/{item['name']}")
                errors.append(message)
                print(f"  ERROR {message}", file=sys.stderr)
                if args.download:
                    break
        status = "failed" if errors else "verified"
        report["repositories"].append(dict(repo_id=rid, revision=entry["revision"],
                                           status=status, errors=errors, directory=str(entry["directory"])))
        print(f"  {status}", flush=True)
    if preview:
        print("Preview only. Use --download to fetch files or --verify-only to audit the cache.")
        return 0
    if args.report:
        destination = args.report.expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if any(r["status"] != "verified" for r in report["repositories"]):
        return 1
    print("MODEL_FILES_VERIFIED")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
