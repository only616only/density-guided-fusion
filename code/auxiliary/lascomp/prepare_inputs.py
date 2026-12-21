"""Freeze the common scans, benchmark transforms, and current comparison outputs."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


SCENES = [
    ("redwood_06145", "Redwood", "Table"),
    ("redwood_09639", "Redwood", "Exe-Chair"),
    ("redwood_05452", "Redwood", "Out-Chair"),
    ("redwood_05117", "Redwood", "Old-Chair"),
    ("redwood_06127", "Redwood", "Vase"),
    ("redwood_07306", "Redwood", "Off-Can"),
    ("redwood_06188", "Redwood", "Vespa"),
    ("redwood_06830", "Redwood", "Tricycle"),
    ("synthetic_horse", "Synthetic", "Horse"),
    ("synthetic_max-planck", "Synthetic", "Max-Planck"),
    ("synthetic_armadillo", "Synthetic", "Armadillo"),
    ("synthetic_cow", "Synthetic", "Cow"),
    ("synthetic_homer", "Synthetic", "Homer"),
    ("synthetic_teapot", "Synthetic", "Teapot"),
    ("synthetic_stanford-bunny", "Synthetic", "Bunny"),
    ("synthetic_nefertiti", "Synthetic", "Nefertiti"),
    ("synthetic_bimba", "Synthetic", "Bimba"),
    ("synthetic_ogre", "Synthetic", "Ogre"),
]
ROTATION = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    bundle = args.bundle.resolve()
    current = workspace / "output/统一方法_18场景验证_20261216"
    baselines = workspace / "output/18场景单视角验证_20261215/comparators"
    references = workspace / "output/点云质量优化_20261215/reference"
    official = workspace / "tmp/lascomp_2602_18735/official"
    bundle.mkdir(parents=True, exist_ok=True)
    for name in ("inputs", "reference", "code", "provenance"):
        (bundle / name).mkdir(exist_ok=True)
    shutil.copy2(current / "code/shape_metrics.py", bundle / "code/shape_metrics.py")
    import sys
    sys.path.insert(0, str(bundle / "code"))
    from shape_metrics import ply

    tree = ast.parse((official / "run_lascomp_text_condition.py").read_text())
    prompts = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "text_dict" for t in node.targets)
    )
    protocol = {
        "schema_version": 1,
        "paper": "https://arxiv.org/abs/2602.18735",
        "repository": "https://github.com/DavidYan2001/LaS-Comp",
        "official_commit": "0da46f2569b484986d3737d97213428db962161f",
        "backbone": "TRELLIS-text-xlarge",
        "conditioning": "Official benchmark class prompts, fixed before inference",
        "seed": 1,
        "sparse_structure_steps": 100,
        "slat_steps": 25,
        "cfg_strength": 1.0,
        "cfg_interval": [0.5, 1.0],
        "rescale_t": 3.0,
        "alpha_eta": 0.1,
        "optimization_step": 1,
        "lr_sample": 1e-5,
        "resolution": 64,
        "normalization": {
            "bbox_source": "Union of GT and scan, following Redwood benchmark normalization for all scenes.",
            "synthetic_adaptation": "Public Synthetic benchmark uses GT alone. These scans contain small outlying observations, so their bbox is expanded to include them before voxelization.",
            "rotation": ROTATION.tolist(),
            "model_formula": "(original @ rotation.T - center) / scale",
            "center": "Midpoint of rotated bounding box",
            "scale": "Longest side of rotated bounding box",
            "bounds": [-0.5, 0.5],
            "cropping": "None. Reject preparation if any input lies outside the model cube.",
        },
        "sampling": {
            "surface_samples": 20 * 16384,
            "eval_points": 16384,
            "primary": "Official benchmark: concatenate sampled mesh and scan, then Open3D FPS",
            "secondary": "Official single example: sampled mesh, then Open3D FPS",
            "seed": 1,
        },
        "evaluation": {
            "coordinate_system": "Original common scan coordinates after inverse transform",
            "query": "All original scan points, including scenes with fewer than 16384",
            "UCD_x10000": "Mean squared nearest-neighbour distance from scan to completion * 10000",
            "UHD_x100": "Maximum nearest-neighbour Euclidean distance from scan to completion * 100",
            "ours_version": "统一方法_18场景验证_20261216",
            "scope": "Internal comparison on 18 scenes previously used in Ours development",
        },
        "implementation_choices": [
            "Text-conditioned public TRELLIS implementation. Direct3D-S2 code is not released.",
            "Paper/single-example sampler settings are used. Public batch defaults differ.",
            "Rotation follows README for already y-up common inputs, preserving handedness.",
            "Only mesh is decoded. Gaussian/radiance-field rendering is not used in the evaluation.",
            "Encoder checkpoint is explicitly added to the standard TRELLIS pipeline.",
            "Retain alpha_eta=0.1 from public sampler, whose noise expression differs from paper notation.",
            "Use GT+scan bounding boxes for Synthetic as well, retaining every common scan point.",
        ],
    }
    protocol_path = bundle / "protocol.json"
    save_json(protocol_path, protocol)
    scenes = []
    worst_error = 0.0
    for key, dataset, name in SCENES:
        with np.load(baselines / f"{key}.npz", allow_pickle=False) as data:
            arrays = {field: np.asarray(data[field], dtype=np.float64) for field in data.files}
        with np.load(references / f"{key}.npz", allow_pickle=False) as data:
            if not np.array_equal(arrays["scan"], data["scan"]) or not np.array_equal(arrays["gt"], data["gt"]):
                raise ValueError(f"Reference mismatch: {key}")
        scan, gt = arrays["scan"], arrays["gt"]
        ours_path = current / "run/clouds" / key / "eval16384.ply"
        ours = ply(ours_path)
        if ours.shape != (16384, 3) or len(np.unique(ours, axis=0)) != 16384:
            raise ValueError(f"Invalid Ours point count: {key}")
        rotated = scan @ ROTATION.T
        rotated_gt = gt @ ROTATION.T
        source = np.concatenate([rotated_gt, rotated])
        low, high = source.min(axis=0), source.max(axis=0)
        center = (low + high) / 2
        scale = float(np.max(high - low))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Degenerate normalization: {key}")
        model = np.asarray((rotated - center) / scale, dtype=np.float32)
        if not np.isfinite(model).all() or np.any(model < -0.5) or np.any(model > 0.5):
            raise ValueError(f"Input would be cropped: {key}")
        restored = (model.astype(float) * scale + center) @ ROTATION
        error = float(np.max(np.abs(restored - scan)))
        worst_error = max(error, worst_error)
        directory = bundle / "inputs" / key
        directory.mkdir(exist_ok=True)
        partial_path = directory / "partial.npz"
        np.savez_compressed(partial_path, scan_original=scan, scan_model=model)
        reference_path = bundle / "reference" / f"{key}.npz"
        np.savez_compressed(reference_path, scan=scan, gt=gt, Ours=ours,
                            **{m: arrays[m] for m in ("PoinTr", "GenPC", "ComPC")})
        scene = {
            "key": key, "dataset": dataset, "name": name,
            "prompt": prompts[key.split("_", 1)[1]],
            "partial": str(partial_path.relative_to(bundle)),
            "partial_sha256": sha(partial_path),
            "reference": str(reference_path.relative_to(bundle)),
            "reference_sha256": sha(reference_path),
            "original_scan_count": len(scan),
            "model_scan_count": len(model),
            "model_bounds": [model.min(0).tolist(), model.max(0).tolist()],
            "roundtrip_max_abs": error,
            "gt_only_bbox_outside_scan_count": int(np.any(
                np.abs((rotated - (rotated_gt.min(0) + rotated_gt.max(0)) / 2)
                       / np.max(np.ptp(rotated_gt, axis=0))) > 0.5, axis=1).sum()),
            "transform": {"rotation": ROTATION.tolist(), "center": center.tolist(), "scale": scale},
            "source_sha256": {
                "comparators": sha(baselines / f"{key}.npz"),
                "reference": sha(references / f"{key}.npz"),
                "ours": sha(ours_path),
            },
        }
        scenes.append(scene)
    save_json(bundle / "inputs/manifest.json", {
        "schema_version": 1, "protocol_sha256": sha(protocol_path), "scenes": scenes,
    })
    shutil.copy2(current / "figures/render_manifest.json", bundle / "reference/cameras.json")
    shutil.copytree(official, bundle / "official", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
    code_hashes = {str(p.relative_to(bundle / "official")): sha(p)
                   for p in sorted((bundle / "official").rglob("*")) if p.is_file()}
    save_json(bundle / "provenance/official_files.json", code_hashes)
    save_json(bundle / "provenance/preparation.json", {
        "state": "INPUTS_PREPARED_GPU_PENDING", "scenes": len(scenes),
        "inputs_cropped": 0, "roundtrip_max_abs": worst_error,
        "official_commit": protocol["official_commit"],
        "ours_source": str(current.relative_to(workspace)),
    })
    print(f"PREPARED {len(scenes)} scenes. No cropped points. Roundtrip error {worst_error:.3g}.")
    print("GPU inference pending.")


if __name__ == "__main__":
    main()
