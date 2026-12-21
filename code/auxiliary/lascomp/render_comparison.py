"""Render four-column point-cloud comparison sheets for the frozen bundle."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import tempfile
import time

import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_BUNDLE = HERE.parent
COLUMNS = ("Partial", "LaS-Comp", "Ours", "Reference shape")
RENDER_METHODS = ("scan", "LaSComp", "Ours", "gt")
POINT_RADIUS = 2.94
PANEL_WIDTH = 620
PANEL_HEIGHT = 504
SUPERSAMPLE = 3


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inputs(bundle):
    """Validate frozen inputs and return scenes, camera metadata, and outputs."""
    import compare_results

    manifest_path = bundle / "inputs" / "manifest.json"
    protocol_path = bundle / "protocol.json"
    camera_path = bundle / "reference" / "cameras.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cameras = json.loads(camera_path.read_text(encoding="utf-8"))
    if compare_results.sha256(protocol_path) != manifest.get("protocol_sha256"):
        raise ValueError("Input manifest protocol checksum does not match protocol.json")

    scenes = manifest.get("scenes", [])
    keys = [scene.get("key") for scene in scenes]
    if not scenes or len(keys) != len(set(keys)):
        raise ValueError("Expected a nonempty manifest with distinct scene keys")
    camera_scenes = cameras.get("scenes", {})
    if not isinstance(camera_scenes, dict):
        raise ValueError("Camera file is missing its scenes mapping")

    loaded = []
    errors = []
    for scene in scenes:
        key = scene["key"]
        camera = camera_scenes.get(key)
        if not isinstance(camera, dict):
            errors.append({"key": key, "error": "missing camera metadata"})
            continue
        rotation = np.asarray(camera.get("projection_xyz"), dtype=np.float64)
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            errors.append({"key": key, "error": "invalid projection_xyz"})
            continue
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-8, rtol=0):
            errors.append({"key": key, "error": "projection_xyz is not an orthonormal camera"})
            continue
        try:
            scan, gt, clouds, states = compare_results.load_scene(
                bundle, scene, manifest["protocol_sha256"]
            )
        except Exception as error:
            errors.append({"key": key, "error": f"{type(error).__name__}: {error}"})
            continue
        loaded.append((scene, camera, scan, gt, clouds, states))

    return manifest, camera_path, loaded, errors


def pending_report(bundle, manifest, camera_path, loaded, errors):
    import compare_results

    missing = []
    source_records = {}
    camera_records = {}
    for scene, camera, _scan, _gt, _clouds, states in loaded:
        key = scene["key"]
        partial_path = compare_results.relative_path(bundle, scene["partial"])
        reference_value = scene.get("reference", f"reference/{key}.npz")
        reference_path = compare_results.relative_path(bundle, reference_value)
        source_records[key] = {
            "partial": {"file": str(partial_path.relative_to(bundle)),
                        "sha256": sha256(partial_path)},
            "reference": {"file": str(reference_path.relative_to(bundle)),
                          "sha256": sha256(reference_path)},
            "lascomp": states["LaSComp"],
        }
        if states["LaSComp"]["status"] == "complete":
            run_dir = bundle / "run" / key
            source_records[key]["lascomp_files"] = {
                name: {"file": str((run_dir / name).relative_to(bundle)),
                       "sha256": sha256(run_dir / name)}
                for name in ("done.json", "record.json", "eval16384.ply")
            }
        camera_records[key] = {
            field: camera[field]
            for field in ("yaw_deg", "pitch_deg", "projection_xyz")
            if field in camera
        }
        if states["LaSComp"]["status"] != "complete":
            missing.append({"key": scene["key"], **states["LaSComp"]})
    return {
        "state": "invalid" if errors else "pending" if missing else "ready",
        "protocol_sha256": manifest["protocol_sha256"],
        "planned_scenes": len(manifest["scenes"]),
        "loaded_scenes": len(loaded),
        "completed_lascomp_scenes": len(manifest["scenes"]) - len(missing) - len(errors),
        "camera_file": str(camera_path.relative_to(bundle)),
        "camera_sha256": sha256(camera_path),
        "cameras": camera_records,
        "sources": source_records,
        "missing_lascomp": missing,
        "errors": errors,
        "sheets": [],
    }


def chunks_for_dataset(scenes):
    if len(scenes) <= 5:
        return [scenes]
    midpoint = (len(scenes) + 1) // 2
    return [scenes[:midpoint], scenes[midpoint:]]


def render_scene(scene, camera, scan, gt, clouds, kernel, image_api):
    key = scene["key"]
    rotation = np.asarray(camera["projection_xyz"], dtype=np.float64)
    arrays = [scan, clouds["LaSComp"], clouds["Ours"], gt]
    arrays = [np.asarray(points, dtype=np.float64) for points in arrays]
    for method, points in zip(RENDER_METHODS, arrays):
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError(f"{key} {method}: expected a finite N x 3 cloud")
        if method != "scan" and len(points) != 16384:
            raise ValueError(f"{key} {method}: expected 16384 points, received {len(points)}")

    projected = [points @ rotation.T for points in arrays]
    union = np.vstack(projected)
    lower = union.min(axis=0)
    upper = union.max(axis=0)
    center = (lower + upper) * 0.5
    span = upper - lower
    if np.any(span[:2] <= 0):
        raise ValueError(f"{key}: camera bounds are degenerate")

    scale = 0.91 * min(PANEL_WIDTH / span[0], PANEL_HEIGHT / span[1])
    rendered = []
    for points in projected:
        screen = np.ascontiguousarray(
            (points - center) * (scale * SUPERSAMPLE)
            + [(PANEL_WIDTH * SUPERSAMPLE - 1) * 0.5,
               (PANEL_HEIGHT * SUPERSAMPLE - 1) * 0.5, 0.0]
        )
        pixels = np.full(
            (PANEL_HEIGHT * SUPERSAMPLE, PANEL_WIDTH * SUPERSAMPLE, 3),
            255,
            dtype=np.uint8,
        )
        result = kernel(
            screen, len(screen), PANEL_WIDTH * SUPERSAMPLE,
            PANEL_HEIGHT * SUPERSAMPLE, POINT_RADIUS * SUPERSAMPLE, pixels,
        )
        if result:
            raise ValueError(f"{key}: point renderer returned code {result}")
        panel = image_api.Image.fromarray(pixels)
        panel = panel.resize((PANEL_WIDTH, PANEL_HEIGHT), image_api.Image.Resampling.LANCZOS)
        rendered.append(panel)

    return rendered, {
        "name": scene["name"],
        "dataset": scene["dataset"],
        "projection_xyz": rotation.tolist(),
        "shared_projected_bounds": [lower.tolist(), upper.tolist()],
        "center_after_rotation": center.tolist(),
        "pixels_per_world_unit": scale,
        "panel_size_px": [PANEL_WIDTH, PANEL_HEIGHT],
        "point_radius_pixels": POINT_RADIUS,
        "supersample": SUPERSAMPLE,
        "points": [len(points) for points in arrays],
    }


def assemble_sheet(sheet_number, rows, output_dir, image_api, font):
    image, draw_api = image_api.Image, image_api.ImageDraw
    outside, left, gap, top, header, row_pad = 34, 230, 10, 32, 96, 16
    width = 2 * outside + left + len(COLUMNS) * PANEL_WIDTH + (len(COLUMNS) - 1) * gap
    height = 2 * top + header + len(rows) * (PANEL_HEIGHT + row_pad)
    page = image.new("RGB", (width, height), "white")
    draw = draw_api.Draw(page)
    ink, blue, neutral = "#142737", "#0F42A4", "#526471"

    def centered(x, y, text, size, bold=False, color=ink):
        face = font(size, bold=bold)
        bounds = draw.textbbox((0, 0), text, font=face)
        draw.text((round(x - (bounds[2] + bounds[0]) * 0.5),
                   round(y - (bounds[3] + bounds[1]) * 0.5)), text,
                  font=face, fill=color)

    def rule(y, color, thickness):
        draw.line((outside, y, width - outside, y), fill=color, width=thickness)

    rule(top, ink, 4)
    centered(outside + left * 0.5, top + header * 0.5, "Scene", 42, True)
    for index, title in enumerate(COLUMNS):
        x = outside + left + index * (PANEL_WIDTH + gap) + PANEL_WIDTH * 0.5
        centered(x, top + header * 0.5, title, 46, True, blue if title == "Ours" else ink)
    rule(top + header, ink, 3)

    camera_rows = {}
    for index, (scene, panels, metadata) in enumerate(rows):
        y = top + header + index * (PANEL_HEIGHT + row_pad)
        midpoint_y = y + (PANEL_HEIGHT + row_pad) * 0.5
        center_x = outside + left * 0.5
        centered(center_x, midpoint_y - 15, scene["name"], 36, True)
        centered(center_x, midpoint_y + 34, scene["dataset"], 25, False, neutral)
        for column, panel in enumerate(panels):
            x = outside + left + column * (PANEL_WIDTH + gap)
            page.paste(panel, (x, y + row_pad // 2))
        rule(y + PANEL_HEIGHT + row_pad, "#c9d4db", 2)
        camera_rows[scene["key"]] = metadata

    rule(height - top, ink, 4)
    dataset = rows[0][0]["dataset"]
    stem = f"comparison_{dataset.lower()}_{sheet_number:02d}"
    png_path = output_dir / f"{stem}.png"
    preview_path = output_dir / f"{stem}_preview.png"
    pdf_path = output_dir / f"{stem}.pdf"
    page.save(png_path, dpi=(300, 300), compress_level=3)
    preview_width = 1600
    preview_height = round(preview_width * height / width)
    page.resize((preview_width, preview_height), image.Resampling.LANCZOS).save(
        preview_path, compress_level=3
    )
    pdf_created = False
    try:
        page.save(pdf_path, "PDF", resolution=300)
        pdf_created = True
    except (OSError, ValueError):
        pdf_path = None
    return {
        "dataset": dataset,
        "scenes": [scene["key"] for scene, _panels, _metadata in rows],
        "png": png_path.name,
        "png_sha256": sha256(png_path),
        "preview_png": preview_path.name,
        "pdf": pdf_path.name if pdf_created else None,
        "size_px": [width, height],
        "cameras": camera_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--out", type=Path, help="Default is BUNDLE/comparison/figures")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate input and GPU result records without compiling or drawing")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    output_dir = args.out.resolve() if args.out else bundle / "comparison" / "figures"

    try:
        manifest, camera_path, loaded, errors = load_inputs(bundle)
    except Exception as error:
        print(f"FIGURES_INVALID {type(error).__name__}: {error}")
        return 1
    report = pending_report(bundle, manifest, camera_path, loaded, errors)
    if args.check_only:
        print(f"FIGURES_{report['state'].upper()} checked {report['loaded_scenes']}/{report['planned_scenes']} scenes; "
              f"LaS-Comp {report['completed_lascomp_scenes']}/{report['planned_scenes']} complete")
        for item in report["missing_lascomp"]:
            print(f"PENDING {item['key']}: {', '.join(item.get('missing', []))}")
        for item in errors:
            print(f"INVALID {item['key']}: {item['error']}")
        return 1 if errors else 0

    output_dir.mkdir(parents=True, exist_ok=True)
    if report["state"] != "ready":
        (output_dir / "figure_status.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"FIGURES_{report['state'].upper()} LaS-Comp "
              f"{report['completed_lascomp_scenes']}/{report['planned_scenes']} scenes; "
              f"status: {output_dir / 'figure_status.json'}")
        for item in report["missing_lascomp"]:
            print(f"PENDING {item['key']}: {', '.join(item.get('missing', []))}")
        for item in errors:
            print(f"INVALID {item['key']}: {item['error']}")
        return 1 if errors else 0

    try:
        import render_base
        from PIL import ImageFont
    except ImportError as error:
        print(f"FIGURES_BLOCKED missing rendering dependency: {error}")
        return 1

    started = time.monotonic()
    rendered_by_key = {}
    scenes_by_dataset = {}
    scene_map = {scene["key"]: (scene, camera, scan, gt, clouds, states)
                 for scene, camera, scan, gt, clouds, states in loaded}
    for entry in loaded:
        scenes_by_dataset.setdefault(entry[0]["dataset"], []).append(entry[0]["key"])

    report["state"] = "complete"
    report["columns"] = list(COLUMNS)
    report["renderer"] = {
        "source_sha256": sha256(HERE / "render_comparison.py"),
        "base_sha256": sha256(HERE / "render_base.py"),
        "kernel_sha256": sha256(HERE / "cloud.cpp"),
        "point_radius_px": POINT_RADIUS,
        "supersampling": SUPERSAMPLE,
        "source_versions": {"numpy": np.__version__, "platform": platform.platform()},
        "projection": "orthographic, reference/cameras.json projection_xyz",
        "shared_bounds": "union of Partial, LaS-Comp, Ours, and Reference shape per scene",
    }
    with tempfile.TemporaryDirectory(prefix="render_kernel_", dir=str(output_dir)) as temporary:
        kernel = render_base.compile_kernel(temporary)
        for key, (scene, camera, scan, gt, clouds, _states) in scene_map.items():
            panels, metadata = render_scene(
                scene, camera, scan, gt, clouds, kernel, render_base
            )
            rendered_by_key[key] = (scene, panels, metadata)

    sheets = []
    sheet_number = 1
    for dataset, keys in scenes_by_dataset.items():
        for batch in chunks_for_dataset(keys):
            rows = [rendered_by_key[key] for key in batch]
            sheets.append(assemble_sheet(sheet_number, rows, output_dir,
                                         render_base, render_base.font))
            sheet_number += 1
    report["sheets"] = sheets
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    (output_dir / "render_manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"FIGURES_COMPLETE {len(loaded)} scenes, {len(sheets)} sheets; output: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
