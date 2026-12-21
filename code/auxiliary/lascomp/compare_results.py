"""Compare stored LaSComp predictions with the frozen 18-scene benchmark."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from shape_metrics import Evaluator, ply


POINT_COUNT = 16384
BASELINES = ("PoinTr", "GenPC", "ComPC", "Ours")
PREDICTIONS = {
    "LaSComp": "eval16384.ply",
    "LaSComp (mesh)": "mesh_eval16384.ply",
}
METHODS = ("PoinTr", "GenPC", "ComPC", "LaSComp", "LaSComp (mesh)", "Ours")
METRICS = (
    "UCD_x10000",
    "UHD_x100",
    "missing_precision_pct",
    "missing_recall_pct",
    "missing_F1_pct",
    "seam_coverage_pct",
    "missing_plane_median_pctD",
    "missing_plane_p95_pctD",
    "spacing_median_pctD",
    "spacing_p95_pctD",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_path(bundle, value):
    path = (bundle / value).resolve()
    if not path.is_relative_to(bundle):
        raise ValueError(f"Bundle path escapes its root: {value}")
    return path


def validate_cloud(points, label, fixed_count=False):
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError(f"{label}: expected a nonempty N x 3 array")
    if not np.isfinite(points).all():
        raise ValueError(f"{label}: contains nonfinite coordinates")
    if fixed_count:
        if len(points) != POINT_COUNT:
            raise ValueError(f"{label}: expected {POINT_COUNT} points, received {len(points)}")
        if len(np.unique(points, axis=0)) != POINT_COUNT:
            raise ValueError(f"{label}: output contains repeated coordinates")


def recorded_hash(record, filename):
    """Read the output checksum layouts used by the inference record."""
    for field in ("sha256", "output_sha256", "files"):
        values = record.get(field, {})
        if not isinstance(values, dict) or filename not in values:
            continue
        value = values[filename]
        return value.get("sha256") if isinstance(value, dict) else value
    return None


def load_prediction(bundle, scene, method, protocol):
    directory = bundle / "run" / scene["key"]
    path = directory / PREDICTIONS[method]
    required = [directory / "done.json", directory / "record.json", path]
    missing = [str(item.relative_to(bundle)) for item in required if not item.is_file()]
    if missing:
        return None, dict(status="pending", missing=missing)
    done = json.loads((directory / "done.json").read_text())
    record = json.loads((directory / "record.json").read_text())
    if not isinstance(done, dict) or not isinstance(record, dict):
        raise ValueError(f"{scene['key']}: malformed completion record")
    for metadata in (done, record):
        if "protocol_sha256" in metadata and metadata["protocol_sha256"] != protocol:
            raise ValueError(f"{scene['key']}: prediction belongs to a different protocol")
        if "partial_sha256" in metadata and metadata["partial_sha256"] != scene["partial_sha256"]:
            raise ValueError(f"{scene['key']}: prediction belongs to a different input")
    digest = sha256(path)
    expected = recorded_hash(record, path.name) or recorded_hash(done, path.name)
    if expected is not None and digest != expected:
        raise ValueError(f"{scene['key']}: prediction checksum mismatch for {path.name}")
    points = ply(path)
    validate_cloud(points, f"{scene['key']} {method}", fixed_count=True)
    return points, dict(status="complete", file=str(path.relative_to(bundle)), sha256=digest)


def load_scene(bundle, scene, protocol):
    key = scene["key"]
    path = relative_path(bundle, scene["partial"])
    if sha256(path) != scene["partial_sha256"]:
        raise ValueError(f"{key}: partial input checksum mismatch")
    with np.load(path, allow_pickle=False) as partial:
        original = partial["scan_original"].copy()
        model = partial["scan_model"].copy()
    validate_cloud(original, f"{key} original scan")
    validate_cloud(model, f"{key} model scan")
    if original.shape != model.shape:
        raise ValueError(f"{key}: input transform changed the number of points")
    transform = scene["transform"]
    rotation = np.asarray(transform["rotation"], dtype=np.float64)
    center = np.asarray(transform["center"], dtype=np.float64)
    scale = float(transform["scale"])
    if rotation.shape != (3, 3) or center.shape != (3,) or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"{key}: malformed input transform")
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12, rtol=0)
    expected = ((original @ rotation.T - center) / scale).astype(np.float32)
    np.testing.assert_array_equal(expected, model)
    reference_path = relative_path(bundle, scene.get("reference", f"reference/{key}.npz"))
    if scene.get("reference_sha256") and sha256(reference_path) != scene["reference_sha256"]:
        raise ValueError(f"{key}: reference checksum mismatch")
    with np.load(reference_path, allow_pickle=False) as reference:
        scan, gt = reference["scan"].copy(), reference["gt"].copy()
        np.testing.assert_array_equal(scan, original)
        clouds = {method: reference[method].copy() for method in BASELINES}
    validate_cloud(gt, f"{key} reference shape")
    for method, points in clouds.items():
        validate_cloud(points, f"{key} {method}", fixed_count=True)
    states = {method: dict(status="complete", source="frozen_reference") for method in BASELINES}
    for method in PREDICTIONS:
        points, states[method] = load_prediction(bundle, scene, method, protocol)
        if points is not None:
            clouds[method] = points
    return scan, gt, clouds, states


def evaluate_cloud(evaluator, points):
    distances = cKDTree(points).query(evaluator.obs)[0]
    output = dict(UCD_x10000=float(np.mean(distances * distances) * 1e4),
                  UHD_x100=float(distances.max() * 1e2))
    far = points[evaluator.margin(points) > evaluator.tol]
    if len(far):
        score = evaluator.score(points)
        output.update(
            missing_precision_pct=float(score["precision"]),
            missing_recall_pct=float(score["recall"]),
            missing_F1_pct=float(score["F1"]),
            seam_coverage_pct=float(score["seam"]),
            missing_plane_median_pctD=float(score["rough"]),
            missing_plane_p95_pctD=float(score["rough95"]),
            spacing_median_pctD=float(score["spacing"]),
            spacing_p95_pctD=float(score["spacing95"]),
        )
    else:
        tree = cKDTree(points)
        recall = 100 * float(np.mean(tree.query(evaluator.missing)[0] <= evaluator.tol))
        output.update(
            missing_precision_pct=0.0,
            missing_recall_pct=recall,
            missing_F1_pct=0.0,
            seam_coverage_pct=100 * float(np.mean(tree.query(evaluator.seam)[0] <= evaluator.tol)),
            missing_plane_median_pctD=None,
            missing_plane_p95_pctD=None,
            spacing_median_pctD=None,
            spacing_p95_pctD=None,
        )
    return output


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(scenes, rows):
    datasets = list(dict.fromkeys(scene["dataset"] for scene in scenes)) + ["All"]
    means = {}
    for dataset in datasets:
        selected = [row for row in rows if dataset == "All" or row["dataset"] == dataset]
        planned = sum(dataset == "All" or scene["dataset"] == dataset for scene in scenes)
        means[dataset] = {}
        for method in METHODS:
            complete = [row for row in selected if row["method"] == method and row["status"] == "complete"]
            values = {}
            for metric in METRICS:
                valid = [row[metric] for row in complete if row[metric] is not None]
                values[metric] = float(np.mean(valid)) if len(complete) == planned and len(valid) == planned else None
            means[dataset][method] = dict(completed=len(complete), planned=planned,
                                          complete=len(complete) == planned, **values)
    return means


def latex_escape(value):
    substitutions = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                     "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}"}
    return "".join(substitutions.get(character, character) for character in value)


def paper_tables(path, scenes, rows, means):
    lookup = {(row["key"], row["method"]): row for row in rows}
    lines = ["% Requires booktabs, graphicx and xcolor.",
             "% LaSComp uses mesh+scan; LaSComp (mesh) uses the generated mesh alone.",
             r"\providecommand{\OursValue}[1]{\textcolor[rgb]{0.08,0.29,0.59}{#1}}"]
    for dataset in dict.fromkeys(scene["dataset"] for scene in scenes):
        group = [scene for scene in scenes if scene["dataset"] == dataset]
        columns = [(scene["name"], {method: lookup[scene["key"], method] for method in METHODS}) for scene in group]
        columns.append(("Average", means[dataset]))
        lines.extend([
            r"\begin{table*}[t]", r"\centering",
            r"\caption{Observed-scan consistency on " + latex_escape(dataset) +
            r". Values are UCD $\times10^4$ / UHD $\times10^2$ ($\downarrow$). "
            r"Bold marks the lowest unrounded value. Dashes indicate pending results.}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}l" + "c" * len(columns) + "@{}}",
            r"\toprule", "Method & " + " & ".join(latex_escape(name) for name, _ in columns) + r" \\",
            r"\midrule",
        ])
        for method in METHODS:
            if method == "Ours":
                lines.append(r"\midrule")
            cells = []
            for _, values in columns:
                parts = []
                for metric in METRICS[:2]:
                    value = values[method].get(metric)
                    available = [entry.get(metric) for entry in values.values() if entry.get(metric) is not None]
                    text = "--" if value is None else f"{value:.2f}"
                    if value is not None and value == min(available):
                        text = r"\textbf{" + text + "}"
                    if method == "Ours":
                        text = r"\OursValue{" + text + "}"
                    parts.append(text)
                cells.append("/".join(parts))
            label = r"\OursValue{\textbf{Ours}}" if method == "Ours" else latex_escape(method)
            lines.append(label + " & " + " & ".join(cells) + r" \\")
        lines.extend([r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, help="Default is BUNDLE/comparison")
    parser.add_argument("--check-only", action="store_true", help="Validate inputs and result files without scoring")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    out = args.out.resolve() if args.out else bundle / "comparison"
    manifest = json.loads((bundle / "inputs/manifest.json").read_text())
    scenes = manifest["scenes"]
    if manifest.get("schema_version") != 1 or not scenes:
        parser.error("Expected a nonempty input manifest with schema_version=1")
    keys = [scene["key"] for scene in scenes]
    if len(set(keys)) != len(keys) or any(key in (".", "..") or Path(key).name != key for key in keys):
        parser.error("Scene keys must be distinct directory names")
    if sha256(bundle / "protocol.json") != manifest["protocol_sha256"]:
        parser.error("Input manifest protocol checksum does not match protocol.json")
    out.mkdir(parents=True, exist_ok=True)
    status = dict(protocol_sha256=manifest["protocol_sha256"], planned_scenes=len(scenes),
                  check_only=args.check_only, scenes={}, errors=[])
    rows = []
    for scene in scenes:
        try:
            scan, gt, clouds, states = load_scene(bundle, scene, manifest["protocol_sha256"])
            status["scenes"][scene["key"]] = states
            if args.check_only:
                continue
            evaluator = Evaluator(scan, gt)
            for method in METHODS:
                state = states[method]
                values = dict.fromkeys(METRICS)
                if method in clouds:
                    values = evaluate_cloud(evaluator, clouds[method])
                rows.append(dict(key=scene["key"], dataset=scene["dataset"], scene=scene["name"],
                                 method=method, status=state["status"],
                                 n=POINT_COUNT if method in clouds else None, **values))
        except Exception as error:
            status["errors"].append(dict(key=scene["key"], error=f"{type(error).__name__}: {error}"))
    completed = sum(all(states[method]["status"] == "complete" for method in PREDICTIONS)
                    for states in status["scenes"].values())
    status["completed_lascomp_scenes"] = completed
    status["state"] = "invalid" if status["errors"] else "complete" if completed == len(scenes) else "pending"
    (out / "status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
    if status["errors"]:
        print(json.dumps(status["errors"], indent=2, ensure_ascii=False), file=sys.stderr)
        return 1
    if args.check_only:
        print(f"INPUTS_AND_EXISTING_RESULTS_CHECKED {len(scenes)} scenes; LaSComp {completed}/{len(scenes)} complete")
        print(f"Status: {out / 'status.json'}")
        return 0
    means = summarize(scenes, rows)
    write_csv(out / "metrics.csv", rows)
    (out / "dataset_means.json").write_text(json.dumps(means, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    paper_tables(out / "paper_tables.tex", scenes, rows, means)
    protocol = dict(
        input_protocol_sha256=manifest["protocol_sha256"],
        evaluation_points=POINT_COUNT,
        UCD="mean(scan-to-output nearest-neighbor Euclidean distance squared) * 10000",
        UHD="max(scan-to-output nearest-neighbor Euclidean distance) * 100",
        coordinates="Original scan coordinates, after inverse model normalization",
        LaSComp="Generated mesh samples combined with original scan, then FPS to 16384 points",
        LaSComp_mesh="Generated mesh surface sampled and FPS to 16384 points, without scan concatenation",
        geometry="shape_metrics.Evaluator; missing region outside the adaptive observed-scan coverage band",
        geometry_tolerance="1% of complete reference bounding-box diagonal",
        roughness="12-neighbor local plane residual on output points in the missing region, in percent of reference diagonal",
        averaging="Equal scene weights; dataset means remain null until all its scenes have results",
    )
    (out / "evaluation_protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n")
    print(f"COMPARISON_{'COMPLETE' if completed == len(scenes) else 'PENDING'} LaSComp {completed}/{len(scenes)} scenes")
    print(f"Results: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
