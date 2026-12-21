"""Download the pinned mesh-only checkpoint files with SHA-256 checks and resume."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid(path, item):
    return (path.is_file() and path.stat().st_size == item["size"]
            and sha256(path) == item["sha256"])


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def download(item, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".incomplete")
    if partial.exists() and partial.stat().st_size >= item["size"]:
        if valid(partial, item):
            partial.replace(target)
            return
        partial.rename(partial.with_name(partial.name + f".invalid_{time.time_ns()}"))
    for url in item["urls"]:
        for attempt in range(2):
            print(f"DOWNLOAD {item['path']} from {url.split('/')[2]} attempt {attempt + 1}", flush=True)
            result = subprocess.run([
                "curl", "--fail", "--location", "--continue-at", "-",
                "--connect-timeout", "20", "--max-time", "1800",
                "--retry", "3", "--retry-delay", "3", "--retry-connrefused",
                "--speed-time", "90", "--speed-limit", "32768",
                "--output", str(partial), url,
            ])
            if valid(partial, item):
                partial.replace(target)
                print(f"VERIFIED {item['path']}", flush=True)
                return
            if partial.exists() and partial.stat().st_size >= item["size"]:
                partial.rename(partial.with_name(partial.name + f".invalid_{time.time_ns()}"))
            if result.returncode == 22:
                break
    raise RuntimeError(f"Download incomplete or checksum mismatch: {item['path']}. Re-run to resume.")


def pipeline_config(bundle, manifest):
    template = json.loads((bundle / "provenance/text_pipeline_original.json").read_text())
    pipeline = copy.deepcopy(template)
    args = pipeline["args"]
    args["models"] = {
        "sparse_structure_encoder": "../image/ckpts/ss_enc_conv3d_16l8_fp16",
        "sparse_structure_decoder": "../image/ckpts/ss_dec_conv3d_16l8_fp16",
        "sparse_structure_flow_model": "../text/ckpts/ss_flow_txt_dit_XL_16l8_fp16",
        "slat_decoder_mesh": "../image/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16",
        "slat_flow_model": "../text/ckpts/slat_flow_txt_dit_XL_64l8p2_fp16",
    }
    args["text_cond_model"] = str(bundle / "models/clip")
    protocol = json.loads((bundle / "protocol.json").read_text())
    params = dict(steps=protocol["sparse_structure_steps"],
                  cfg_strength=protocol["cfg_strength"], cfg_interval=protocol["cfg_interval"])
    args["sparse_structure_sampler"]["params"] = {"denoise": params}
    args["slat_sampler"]["params"] = {**params, "steps": protocol["slat_steps"]}
    path = bundle / "models/pipeline/pipeline.json"
    atomic_json(path, pipeline)
    lock = {
        "schema_version": 1,
        "weights_manifest_sha256": sha256(bundle / "weights_manifest.json"),
        "pipeline_sha256": sha256(path),
        "protocol_sha256": sha256(bundle / "protocol.json"),
        "files": {item["path"]: item["sha256"] for item in manifest["files"]},
    }
    atomic_json(bundle / "models/verified.json", lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--small-only", action="store_true", help="Download configuration/tokenizer files up to 5 MiB")
    parser.add_argument("--reuse", type=Path, action="append", default=[], help="Search an existing model-cache directory for identical files")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    manifest = json.loads((bundle / "weights_manifest.json").read_text())
    items = manifest["files"]
    missing = [item for item in items if not valid(bundle / item["path"], item)]
    total = sum(item["size"] for item in missing)
    print(f"Pending {len(missing)}/{len(items)} files, {total / 2**30:.3f} GiB", flush=True)
    if args.check_only:
        print("WEIGHTS_PENDING" if missing else "WEIGHTS_VERIFIED")
        return
    selected = [item for item in missing if not args.small_only or item["size"] <= 5 * 1024**2]
    if shutil.disk_usage(bundle).free < sum(item["size"] for item in selected) + 2 * 1024**3:
        raise RuntimeError("Insufficient disk space for the remaining checkpoint files and temporary space.")
    for item in selected:
        target = bundle / item["path"]
        for directory in args.reuse:
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            matches = list(directory.rglob(Path(item["path"]).name))
            # Hugging Face stores LFS blobs under their content hash.
            matches.extend(directory.rglob(item["sha256"]))
            candidate = next((path for path in matches if valid(path, item)), None)
            if candidate is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(candidate, target)
                print(f"REUSED {item['path']}", flush=True)
                break
        if not valid(target, item):
            download(item, target)
    missing = [item for item in items if not valid(bundle / item["path"], item)]
    if missing:
        print(f"WEIGHTS_PENDING {len(missing)} files, {sum(i['size'] for i in missing) / 2**30:.3f} GiB")
    else:
        pipeline_config(bundle, manifest)
        print("ALL_LASCOMP_WEIGHTS_VERIFIED")


if __name__ == "__main__":
    main()
