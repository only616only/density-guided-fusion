"""Render the two development cases with matched views and fixed detail crops."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

RELEASE = Path(__file__).resolve().parents[2] / "18场景单视角验证_20261215"
PATCH = RELEASE.parent / "座椅与桶身修复_20261215"
CHAIR, CAN = "redwood_09639", "redwood_07306"
SUPERSAMPLE = 3


def camera(yaw, pitch, points, width, height):
    yaw, pitch = np.deg2rad([yaw, pitch])
    c, s, u, v = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    matrix = np.array([[c, 0, -s], [s * v, -u, c * v], [s * u, v, c * u]])
    screen = np.vstack(points) @ matrix.T
    center = (screen.min(0) + screen.max(0)) / 2
    scale = 0.91 * min(width / np.ptp(screen[:, 0]), height / np.ptp(screen[:, 1]))
    return matrix, center, scale


def render(points, view, width, height, radius, kernel):
    matrix, center, scale = view
    ss = SUPERSAMPLE
    frame = np.full((height * ss, width * ss, 3), 255, dtype=np.uint8)
    screen = (points @ matrix.T - center) * (scale * ss) + [(width * ss - 1) / 2, (height * ss - 1) / 2, 0]
    error = kernel(np.ascontiguousarray(screen), len(points), width * ss, height * ss, radius * ss, frame)
    if error:
        raise ValueError(f"Fixed camera projection failed with return code {error}")
    return Image.fromarray(frame)


def plate(rows, path, font, header):
    margin, label, panel, gap, top = 50, 395, 850, 22, 144
    width = 2 * margin + label + 4 * panel + 3 * gap
    height = 2 * margin + top + sum(row[2] for row in rows)
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    ink, blue, secondary = "#142737", "#0F42A4", "#4b6172"
    draw.line((margin, margin, width - margin, margin), fill=ink, width=6)
    draw.text((margin + label / 2, margin + top / 2), "Scene", font=font(66, True), fill=ink, anchor="mm")
    for j, text in enumerate(header):
        x = margin + label + (panel + gap) * j + panel / 2
        draw.text((x, margin + top / 2), text, font=font(66, True), fill=blue if j == 2 else ink, anchor="mm")
    y = margin + top
    draw.line((margin, y, width - margin, y), fill=ink, width=3)
    for name, subtitle, row_height, tiles, crop in rows:
        draw.text((margin + label / 2, y + row_height / 2 - 32), name, font=font(62, True), fill=ink, anchor="mm")
        draw.text((margin + label / 2, y + row_height / 2 + 42), subtitle, font=font(41, False, False), fill=secondary, anchor="mm")
        for j, tile in enumerate(tiles):
            tile = tile.crop(tuple(round(v * SUPERSAMPLE) for v in crop))
            tile.thumbnail((panel, row_height - 24), Image.Resampling.LANCZOS)
            x = margin + label + (panel + gap) * j
            canvas.paste(tile, (x + (panel - tile.width) // 2, y + (row_height - tile.height) // 2))
        y += row_height
        draw.line((margin, y, width - margin, y), fill="#cbd7e0", width=3)
    draw.line((margin, y, width - margin, y), fill=ink, width=6)
    canvas.save(path, dpi=(300, 300), compress_level=5)
    canvas.thumbnail((1590, round(canvas.height * 1590 / canvas.width)), Image.Resampling.LANCZOS)
    canvas.save(path.with_name(path.stem + "_preview.png"), compress_level=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clouds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--patch", type=Path, required=True)
    args = parser.parse_args()
    release = args.release.resolve()
    patch = args.patch.resolve()
    sys.path.append(str(release / "code"))
    from render import compile_kernel, font, ply

    args.out.mkdir(parents=True, exist_ok=True)
    config = json.loads((patch / "comparison/camera.json").read_text())["scenes"]
    panels, alternate, records = {}, {}, {}
    with TemporaryDirectory(prefix="render_", dir=args.out.resolve()) as temp:
        kernel = compile_kernel(temp)
        for key, (yaw, pitch) in ((CHAIR, (135, 0)), (CAN, (34, 63))):
            parameters = config[key]
            width, height = parameters["panel_size_px"]
            radius = parameters["point_radius_pixels"]
            old_path = release / "final/clouds" / key / "eval16384.ply"
            new_path = args.clouds / key / "eval16384.ply"
            old, new = ply(old_path), ply(new_path)
            with np.load(release / "comparators" / (key + ".npz"), allow_pickle=False) as ref:
                points = [ref["ComPC"], old, new, ref["gt"]]
            assert all(x.shape == (16384, 3) for x in points)
            view = (np.array(parameters["projection_xyz"]), np.array(parameters["center_after_rotation"]),
                    parameters["pixels_per_world_unit"])
            other_view = camera(yaw, pitch, points, width, height)
            panels[key] = [render(x, view, width, height, radius, kernel) for x in points]
            alternate[key] = [render(x, other_view, width, height, radius, kernel) for x in points]
            for j, archived_column in ((0, 3), (1, 4), (3, 5)):
                image = panels[key][j].resize((width, height), Image.Resampling.LANCZOS)
                assert hashlib.sha256(image.tobytes()).hexdigest() == parameters["panel_rgb_sha256"][archived_column]
            records[key] = dict(ply_sha256=hashlib.sha256(new_path.read_bytes()).hexdigest(),
                                fixed_camera=parameters, secondary_yaw=yaw, secondary_pitch=pitch,
                                secondary_camera=[other_view[0].tolist(), other_view[1].tolist(), other_view[2]])
    labels = ["ComPC", "Ours (previous)", "Ours (unified)", "Reference shape"]
    plate([("Exe-Chair", "Redwood 09639", 940, panels[CHAIR], (87, 0, 533, 504)),
           ("Off-Can", "Redwood 07306", 940, panels[CAN], (87, 0, 533, 504))],
          args.out / "两场景新旧对照.png", font, labels)
    plate([("Exe-Chair", "Seat joint", 530, panels[CHAIR], (199, 179, 429, 329)),
           ("Exe-Chair", "Side view", 900, alternate[CHAIR], (88, 0, 532, 504)),
           ("Off-Can", "Upper rim", 430, panels[CAN], (113, 6, 513, 187)),
           ("Off-Can", "Top view", 890, alternate[CAN], (70, 0, 550, 504))],
          args.out / "接缝与桶口_局部放大.png", font, labels)
    (args.out / "局部图渲染记录.json").write_text(json.dumps(records, indent=2))
    print("Fixed-camera comparator images match the archived raster", flush=True)


if __name__ == "__main__":
    main()
