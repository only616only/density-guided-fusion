"""Run the pinned LaS-Comp text pipeline on the frozen common scans."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback
import uuid


OUTPUT_FILES = ("mesh.glb", "mesh_eval16384.ply", "eval16384.ply")
MODEL_NAMES = {
    "sparse_structure_encoder", "sparse_structure_decoder",
    "sparse_structure_flow_model", "slat_flow_model", "slat_decoder_mesh",
}
SAMPLING = {
    "seed": 1, "sparse_structure_steps": 100, "slat_steps": 25,
    "cfg_strength": 1.0, "cfg_interval": [0.5, 1.0], "rescale_t": 3.0,
    "alpha_eta": 0.1, "optimization_step": 1, "lr_sample": 1e-5,
    "resolution": 64,
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def object_sha256(value):
    content = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def atomic_json(path, data):
    pending = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def bundle_path(bundle, value):
    path = (bundle / value).resolve()
    if not path.is_relative_to(bundle):
        raise ValueError(f"Path escapes the bundle root: {value}")
    return path


def verify_official(bundle, official):
    source_path = bundle / "provenance/official_files.json"
    expected = read_json(source_path)
    if not isinstance(expected, dict) or not expected:
        raise ValueError("The official source manifest is empty or malformed")
    for relative, digest in expected.items():
        path = bundle_path(official, relative)
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Official source checksum mismatch: {relative}")
    actual_python = {
        str(path.relative_to(official))
        for path in official.rglob("*.py")
        if not path.name.startswith("._") and "__MACOSX" not in path.parts
    }
    expected_python = {name for name in expected if name.endswith(".py")}
    if actual_python != expected_python:
        raise ValueError("Official Python source files differ from the frozen source manifest")
    return sha256(source_path)


def verify_weights(bundle, pipeline, protocol_hash):
    manifest_path = bundle / "weights_manifest.json"
    manifest = read_json(manifest_path)
    lock_path = bundle / "models/verified.json"
    lock = read_json(lock_path)
    config_path = pipeline / "pipeline.json"
    if manifest.get("schema_version") != 1 or lock.get("schema_version") != 1:
        raise ValueError("Expected checkpoint manifests with schema_version=1")
    if lock.get("weights_manifest_sha256") != sha256(manifest_path):
        raise ValueError("Checkpoint manifest changed since checkpoint verification")
    if lock.get("protocol_sha256") != protocol_hash:
        raise ValueError("Checkpoint pipeline was configured for a different protocol")
    if lock.get("pipeline_sha256") != sha256(config_path):
        raise ValueError("Local checkpoint pipeline configuration changed")
    files = manifest.get("files", [])
    expected = {item["path"]: item["sha256"] for item in files}
    if not expected or len(expected) != len(files) or lock.get("files") != expected:
        raise ValueError("Checkpoint verification record does not match the pinned files")
    resolved = {}
    for item in files:
        path = bundle_path(bundle, item["path"])
        if not path.is_file() or path.stat().st_size != item["size"]:
            raise ValueError(f"Missing or incomplete checkpoint file: {item['path']}")
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch: {item['path']}")
        resolved[path] = item["sha256"]

    config = read_json(config_path)
    args = config["args"]
    if config.get("name") != "TrellisTextTo3DPipeline" or set(args["models"]) != MODEL_NAMES:
        raise ValueError("Expected the mesh-only text pipeline including its sparse structure encoder")
    for name, prefix in args["models"].items():
        for extension in (".json", ".safetensors"):
            path = (pipeline / f"{prefix}{extension}").resolve()
            if path not in resolved:
                raise ValueError(f"Pipeline model is outside the verified checkpoints: {name}")
    clip = Path(args["text_cond_model"])
    clip = clip.resolve() if clip.is_absolute() else (Path.cwd() / clip).resolve()
    clip_files = [
        path.resolve()
        for path in clip.rglob("*")
        if path.is_file()
        and not path.name.startswith("._")
        and path.name != ".DS_Store"
        and "__MACOSX" not in path.parts
    ]
    if not clip_files or any(path not in resolved for path in clip_files):
        raise ValueError("Text encoder/tokenizer directory contains unverified or missing files")
    return {
        "weights_manifest_sha256": sha256(manifest_path),
        "weights_verification_sha256": sha256(lock_path),
        "pipeline_sha256": sha256(config_path),
    }


def preflight(args):
    bundle = args.bundle.resolve()
    official = (args.official or bundle / "official").resolve()
    pipeline = (args.pipeline or bundle / "models/pipeline").resolve()
    protocol_path = bundle / "protocol.json"
    protocol_hash = sha256(protocol_path)
    protocol = read_json(protocol_path)
    for name, value in SAMPLING.items():
        if protocol.get(name) != value:
            raise ValueError(f"Protocol value does not match this runner: {name}")
    if protocol["sampling"]["surface_samples"] != 20 * 16384:
        raise ValueError("Expected 327680 uniformly sampled mesh surface points")
    if protocol["sampling"]["eval_points"] != 16384 or protocol["sampling"]["seed"] != 1:
        raise ValueError("Expected 16384 evaluation points with sampling seed 1")
    manifest_path = bundle / "inputs/manifest.json"
    manifest = read_json(manifest_path)
    scenes = manifest.get("scenes", [])
    if manifest.get("schema_version") != 1 or not scenes:
        raise ValueError("Expected a nonempty input manifest with schema_version=1")
    if manifest.get("protocol_sha256") != protocol_hash:
        raise ValueError("Input manifest does not match protocol.json")
    keys = [scene["key"] for scene in scenes]
    if len(keys) != len(set(keys)) or any(key in (".", "..") or Path(key).name != key for key in keys):
        raise ValueError("Scene keys must be distinct directory names")
    selected = keys if args.keys is None else [key.strip() for key in args.keys.split(",")]
    if not selected or len(selected) != len(set(selected)) or any(key not in keys for key in selected):
        raise ValueError("--keys must select distinct keys from inputs/manifest.json")
    scenes = [scene for scene in scenes if scene["key"] in selected]
    for scene in scenes:
        path = bundle_path(bundle, scene["partial"])
        if not path.is_file() or sha256(path) != scene["partial_sha256"]:
            raise ValueError(f"Input checksum mismatch: {scene['key']}")
        if not isinstance(scene["prompt"], str) or not scene["prompt"].strip():
            raise ValueError(f"Missing frozen class prompt: {scene['key']}")
    identity = {
        "protocol_sha256": protocol_hash,
        "inputs_manifest_sha256": sha256(manifest_path),
        "official_source_manifest_sha256": verify_official(bundle, official),
        "inference_code_sha256": sha256(Path(__file__).resolve()),
        **verify_weights(bundle, pipeline, protocol_hash),
    }
    return bundle, official, pipeline, scenes, identity


def scene_identity(identity, scene):
    return {**identity, "key": scene["key"], "partial_sha256": scene["partial_sha256"],
            "scene_sha256": object_sha256(scene)}


def completed(directory, identity):
    done_path = directory / "done.json"
    if not done_path.is_file():
        return False
    done = read_json(done_path)
    for name, value in identity.items():
        if done.get(name) != value:
            raise ValueError(f"Existing completed result uses different {name}: {directory}")
    record_path = directory / "record.json"
    if not record_path.is_file() or sha256(record_path) != done.get("record_sha256"):
        raise ValueError(f"Completed inference record checksum mismatch: {directory}")
    record = read_json(record_path)
    if record.get("identity") != identity:
        raise ValueError(f"Completed inference identity mismatch: {directory}")
    expected = done.get("output_sha256", {})
    if set(expected) != set(OUTPUT_FILES) or record.get("output_sha256") != expected:
        raise ValueError(f"Completed output checksum list is malformed: {directory}")
    for name, digest in expected.items():
        path = directory / name
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f"Completed output checksum mismatch: {path}")
    return True


@contextmanager
def scene_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another inference process owns {directory}") from error
        yield


@contextmanager
def attempt_log(path):
    sys.stdout.flush()
    sys.stderr.flush()
    saved_stdout, saved_stderr = os.dup(1), os.dup(2)
    try:
        with path.open("w", encoding="utf-8", buffering=1) as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            with redirect_stdout(log), redirect_stderr(log):
                yield
                log.flush()
    finally:
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        os.close(saved_stdout)
        os.close(saved_stderr)


def validate_cloud(points, label, np, fixed_count=False):
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError(f"{label} must be a nonempty finite N x 3 array")
    if fixed_count and (len(points) != 16384 or len(np.unique(points, axis=0)) != 16384):
        raise ValueError(f"{label} must contain exactly 16384 distinct coordinates")


def load_partial(bundle, scene, np):
    with np.load(bundle_path(bundle, scene["partial"]), allow_pickle=False) as data:
        original = data["scan_original"].copy()
        model = data["scan_model"].copy()
    validate_cloud(original, "Original scan", np)
    validate_cloud(model, "Model scan", np)
    if original.dtype != np.float64 or model.dtype != np.float32 or original.shape != model.shape:
        raise ValueError("Prepared scan arrays have unexpected dtypes or point counts")
    transform = scene["transform"]
    rotation = np.asarray(transform["rotation"], dtype=np.float64)
    center = np.asarray(transform["center"], dtype=np.float64)
    scale = float(transform["scale"])
    if rotation.shape != (3, 3) or center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Malformed input rotation or center")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Input normalization scale must be finite and positive")
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-12, rtol=0)
    expected = ((original @ rotation.T - center) / scale).astype(np.float32)
    np.testing.assert_array_equal(model, expected)
    if np.any(model < -0.5) or np.any(model > 0.5):
        raise ValueError("Prepared input would be cropped by the official voxelizer")
    return original, model, rotation, center, scale


def write_cloud(path, points, o3d, np):
    validate_cloud(points, path.name, np, fixed_count=True)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    if not o3d.io.write_point_cloud(str(path), cloud, write_ascii=False, compressed=False):
        raise RuntimeError(f"Open3D failed to save {path}")
    saved = np.asarray(o3d.io.read_point_cloud(str(path)).points)
    np.testing.assert_array_equal(saved, points)


def run_scene(bundle, official, pipeline_path, scene, identity, attempt):
    os.environ["ATTN_BACKEND"] = "xformers"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(official))
    import numpy as np
    import open3d as o3d
    import torch
    import torch.nn.functional as F
    import trimesh
    from run_lascomp_text_condition_single import voxelize_unit_cube
    from trellis.pipelines import TrellisTextTo3DPipeline, samplers

    if not torch.cuda.is_available():
        raise RuntimeError("LaS-Comp inference requires a CUDA GPU")
    torch.set_grad_enabled(True)
    random.seed(1)
    np.random.seed(1)
    o3d.utility.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    original, model, rotation, center, scale = load_partial(bundle, scene, np)
    started = time.perf_counter()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    loading = time.perf_counter()
    pipeline = TrellisTextTo3DPipeline.from_pretrained(str(pipeline_path))
    pipeline.sparse_structure_sampler = samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5)
    pipeline.sparse_structure_sampler_params = {
        "denoise": {"steps": 100, "cfg_strength": 1.0, "cfg_interval": [0.5, 1.0]},
    }
    pipeline.slat_sampler = samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5)
    pipeline.slat_sampler_params = {"steps": 25, "cfg_strength": 1.0, "cfg_interval": [0.5, 1.0]}
    pipeline.cuda()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - loading

    xyz = torch.from_numpy(model)
    ss, kept, _ = voxelize_unit_cube(xyz, resolution=64, open_upper_bound=False)
    if len(kept) != len(model):
        raise ValueError("Official voxelizer discarded prepared input points")
    mask = F.avg_pool3d(ss.float().squeeze(0).unsqueeze(0), kernel_size=4, stride=4)
    mask = (mask > 0.0).float()
    denoising = time.perf_counter()
    # The official sampler enables gradients internally for IAS.
    sparse, decoded = pipeline.run_lascomp(
        mask=mask.unsqueeze(0).cuda().float(), ss=ss.unsqueeze(0).cuda().float(),
        alpha_eta=0.1, optimization_step=1, lr_sample=1e-5, rescale_t=3.0,
        prompt=scene["prompt"], seed=1, formats=["mesh"],
    )
    torch.cuda.synchronize()
    inference_seconds = time.perf_counter() - denoising
    mesh_result = decoded["mesh"][0]
    vertices = mesh_result.vertices.detach().cpu().numpy()
    faces = mesh_result.faces.detach().cpu().numpy()
    validate_cloud(vertices, "Decoded mesh vertices", np)
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("Decoded mesh has no triangle faces")
    if not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Decoded mesh contains invalid triangle indices")
    sampling = time.perf_counter()
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    o3d.utility.random.seed(1)
    sampled = np.asarray(mesh.sample_points_uniformly(20 * 16384).points).copy()
    validate_cloud(sampled, "Sampled mesh", np)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(sampled)
    mesh_points = np.asarray(cloud.farthest_point_down_sample(16384).points).copy()
    cloud.points = o3d.utility.Vector3dVector(np.vstack([sampled, model]))
    merged_points = np.asarray(cloud.farthest_point_down_sample(16384).points).copy()
    mesh_points = (mesh_points.astype(np.float64) * scale + center) @ rotation
    merged_points = (merged_points.astype(np.float64) * scale + center) @ rotation
    original_vertices = (vertices.astype(np.float64) * scale + center) @ rotation
    trimesh.Trimesh(vertices=original_vertices, faces=faces, process=False).export(str(attempt / "mesh.glb"))
    if not (attempt / "mesh.glb").is_file() or (attempt / "mesh.glb").stat().st_size == 0:
        raise RuntimeError("Mesh export produced an empty file")
    write_cloud(attempt / "mesh_eval16384.ply", mesh_points, o3d, np)
    write_cloud(attempt / "eval16384.ply", merged_points, o3d, np)
    sampling_seconds = time.perf_counter() - sampling
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    versions = {}
    for name in ("torch", "torchvision", "xformers", "open3d", "numpy", "trimesh", "transformers", "spconv-cu121", "kaolin"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "schema_version": 1, "status": "complete", "identity": identity,
        "protocol_sha256": identity["protocol_sha256"], "partial_sha256": scene["partial_sha256"],
        "key": scene["key"], "dataset": scene["dataset"], "name": scene["name"], "prompt": scene["prompt"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "sampling": {**SAMPLING, "sigma_min": 1e-5, "surface_samples": 20 * 16384,
                     "eval_points": 16384, "formats": ["mesh"],
                     "primary": "sampled mesh + model scan, then Open3D FPS",
                     "secondary": "sampled mesh, then Open3D FPS", "fps_start_index": 0},
        "transform": scene["transform"], "original_scan_count": len(original),
        "model_scan_count": len(model), "voxelized_input_count": len(kept),
        "occupied_input_voxels": int(ss.sum().item()), "predicted_voxels": int(len(sparse)),
        "mesh_vertices": int(len(vertices)), "mesh_triangles": int(len(faces)),
        "output_coordinate_system": "original common scan coordinates",
        "timing_seconds": {"pipeline_load": load_seconds, "inference": inference_seconds,
                           "surface_sampling_export": sampling_seconds, "total": time.perf_counter() - started},
        "gpu": {"name": properties.name, "compute_capability": [properties.major, properties.minor],
                "total_memory_bytes": properties.total_memory,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved()},
        "runtime": {"python": sys.version, "platform": platform.platform(), "packages": versions,
                    "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                    "attention_backend": os.environ["ATTN_BACKEND"]},
        "attempt": str(attempt.relative_to(bundle)),
        "output_sha256": {name: sha256(attempt / name) for name in OUTPUT_FILES},
    }


def worker(bundle, official, pipeline, scene, identity):
    directory = bundle / "run" / scene["key"]
    with scene_lock(directory):
        if completed(directory, identity):
            print(f"VERIFIED_SKIP {scene['key']}", flush=True)
            return
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        attempt = directory / "attempts" / f"{timestamp}_{uuid.uuid4().hex[:8]}"
        attempt.mkdir(parents=True)
        log_path = attempt / "inference.log"
        print(f"RUN {scene['key']} log={log_path}", flush=True)
        with attempt_log(log_path):
            try:
                record = run_scene(bundle, official, pipeline, scene, identity, attempt)
                atomic_json(attempt / "record.json", record)
                for name in (*OUTPUT_FILES, "record.json"):
                    (attempt / name).replace(directory / name)
                done = {"schema_version": 1, "status": "complete", **identity,
                        "record_sha256": sha256(directory / "record.json"),
                        "output_sha256": record["output_sha256"],
                        "completed_utc": record["completed_utc"]}
                atomic_json(directory / "done.json", done)
            except BaseException as error:
                traceback.print_exc()
                atomic_json(attempt / "failed.json", {
                    "schema_version": 1, "status": "failed", **identity,
                    "error_type": type(error).__name__, "error": str(error),
                    "failed_utc": datetime.now(timezone.utc).isoformat(),
                })
                raise
        completed(directory, identity)
        print(f"LASCOMP_SCENE_COMPLETE {scene['key']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--official", type=Path, help="Default is BUNDLE/official")
    parser.add_argument("--pipeline", type=Path, help="Default is BUNDLE/models/pipeline")
    parser.add_argument("--keys", help="Comma-separated scene keys. Default is every frozen scene")
    parser.add_argument("--worker-key", help=argparse.SUPPRESS)
    args = parser.parse_args()
    bundle, official, pipeline, scenes, identity = preflight(args)
    if args.worker_key:
        matches = [scene for scene in scenes if scene["key"] == args.worker_key]
        if len(matches) != 1:
            raise ValueError("Worker key is absent from the selected scenes")
        worker(bundle, official, pipeline, matches[0], scene_identity(identity, matches[0]))
        return
    for scene in scenes:
        current_identity = scene_identity(identity, scene)
        if completed(bundle / "run" / scene["key"], current_identity):
            print(f"VERIFIED_SKIP {scene['key']}", flush=True)
            continue
        command = [sys.executable, "-u", str(Path(__file__).resolve()),
                   "--bundle", str(bundle), "--official", str(official), "--pipeline", str(pipeline),
                   "--keys", scene["key"], "--worker-key", scene["key"]]
        result = subprocess.run(command, env={**os.environ, "PYTHONHASHSEED": "1"})
        if result.returncode:
            raise RuntimeError(f"Inference failed for {scene['key']}. Inspect its run directory attempt logs.")
        if not completed(bundle / "run" / scene["key"], current_identity):
            raise RuntimeError(f"Worker exited without a verified completed result: {scene['key']}")
    print(f"LASCOMP_INFERENCE_COMPLETE {len(scenes)} scenes", flush=True)


if __name__ == "__main__":
    main()
