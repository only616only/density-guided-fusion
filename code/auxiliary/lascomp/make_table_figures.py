"""Create Redwood and Synthetic UCD/UHD comparison table figures."""

import argparse
import csv
import hashlib
import html
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_BUNDLE = HERE.parent
METHODS = ("PoinTr", "GenPC", "ComPC", "LaSComp", "Ours")
METRICS = ("UCD_x10000", "UHD_x100")
DATASETS = ("Redwood", "Synthetic")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def number(row, metric):
    value = row.get(metric)
    if row.get("status") != "complete" or value in (None, ""):
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite {metric} for {row.get('key')} {row.get('method')}")
    return result


def load_results(bundle):
    comparison_dir = bundle / "comparison"
    csv_path = comparison_dir / "metrics.csv"
    means_path = comparison_dir / "dataset_means.json"
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"key", "dataset", "scene", "method", "status", *METRICS}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("metrics.csv is missing required fields")
        records = list(reader)
    means = json.loads(means_path.read_text(encoding="utf-8"))

    lookup = {}
    scenes_by_dataset = {dataset: [] for dataset in DATASETS}
    scene_metadata = {}
    for row in records:
        if row["dataset"] not in scenes_by_dataset:
            continue
        key = row["key"]
        dataset = row["dataset"]
        scene_info = (dataset, row["scene"])
        if key not in scene_metadata:
            scene_metadata[key] = scene_info
            scenes_by_dataset[dataset].append(key)
        elif scene_metadata[key] != scene_info:
            raise ValueError(f"Inconsistent scene metadata for {key}")
        pair = (key, row["method"])
        if pair in lookup:
            raise ValueError(f"Duplicate metrics row for {key} {row['method']}")
        lookup[pair] = row

    prepared = {}
    for dataset in DATASETS:
        keys = scenes_by_dataset[dataset]
        expected = 8 if dataset == "Redwood" else 10
        if len(keys) != expected:
            raise ValueError(f"Expected {expected} {dataset} scenes, found {len(keys)}")
        if dataset not in means:
            raise ValueError(f"dataset_means.json is missing {dataset}")

        columns = [(key, scene_metadata[key][1]) for key in keys]
        columns.append((None, "Average"))
        values_by_method = {}
        for method in METHODS:
            method_values = []
            for key, _name in columns[:-1]:
                row = lookup.get((key, method))
                if row is None:
                    raise ValueError(f"metrics.csv is missing {key} {method}")
                method_values.append({metric: number(row, metric) for metric in METRICS})

            average_record = means[dataset].get(method)
            if not isinstance(average_record, dict):
                raise ValueError(f"dataset_means.json is missing {dataset} {method}")
            average_values = {}
            for metric in METRICS:
                value = average_record.get(metric) if average_record.get("complete") else None
                if value is not None:
                    value = float(value)
                    if not math.isfinite(value):
                        raise ValueError(f"Nonfinite dataset average for {dataset} {method} {metric}")
                average_values[metric] = value
            method_values.append(average_values)
            values_by_method[method] = method_values
        prepared[dataset] = {"columns": columns, "values": values_by_method}
    return prepared, csv_path, means_path


def best_cells(values, column_index, metric):
    available = [
        values[method][column_index][metric]
        for method in METHODS
        if values[method][column_index][metric] is not None
    ]
    if not available:
        return set()
    best = min(available)
    return {
        method for method in METHODS
        if values[method][column_index][metric] == best
    }


def layout(dataset, table):
    margin = 30
    method_width = 146
    metric_width = 72
    group_width = metric_width * len(METRICS)
    title_height = 76
    first_header_height = 42
    second_header_height = 34
    row_height = 50
    columns = table["columns"]
    width = margin * 2 + method_width + len(columns) * group_width
    height = margin + title_height + first_header_height + second_header_height + len(METHODS) * row_height + margin
    return {
        "dataset": dataset,
        "table": table,
        "margin": margin,
        "method_width": method_width,
        "metric_width": metric_width,
        "group_width": group_width,
        "title_height": title_height,
        "first_header_height": first_header_height,
        "second_header_height": second_header_height,
        "row_height": row_height,
        "width": width,
        "height": height,
        "table_top": margin + title_height,
    }


def svg_text(x, y, text, size, color="#182a38", weight="400", anchor="middle"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'font-family="Times New Roman, Times, serif" font-size="{size}px" '
            f'font-weight="{weight}" fill="{color}">{html.escape(str(text))}</text>')


def render_svg(spec):
    table = spec["table"]
    width, height = spec["width"], spec["height"]
    margin, method_width = spec["margin"], spec["method_width"]
    metric_width, group_width = spec["metric_width"], spec["group_width"]
    table_top = spec["table_top"]
    first_h = spec["first_header_height"]
    second_h = spec["second_header_height"]
    row_h = spec["row_height"]
    left = margin
    method_x = left
    groups_x = left + method_width
    first_y = table_top
    second_y = first_y + first_h
    body_y = second_y + second_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(margin, 40, f"{spec['dataset']} comparison", 29, weight="700", anchor="start"),
        svg_text(margin, 63, "Observed-scan consistency. UCD ×10⁴ and UHD ×10², lower is better.",
                 15, color="#526471", anchor="start"),
        f'<rect x="{left}" y="{first_y}" width="{spec["width"] - 2 * margin}" height="{first_h + second_h}" fill="#edf3f7"/>',
        svg_text(method_x + method_width * 0.5, first_y + (first_h + second_h) * 0.5 + 5,
                 "Method", 16, weight="700"),
    ]

    for index, (_key, name) in enumerate(table["columns"]):
        x = groups_x + index * group_width
        parts.append(svg_text(x + group_width * 0.5, first_y + 26, name, 15, weight="700"))
        for metric_index, metric_label in enumerate(("UCD", "UHD")):
            metric_x = x + metric_index * metric_width
            parts.append(svg_text(metric_x + metric_width * 0.5,
                                  first_y + first_h + 22, metric_label, 13, color="#526471"))

    values = table["values"]
    for row_index, method in enumerate(METHODS):
        y = body_y + row_index * row_h
        fill = "#eef4ff" if method == "Ours" else "#fff8e7" if method == "LaSComp" else ("#ffffff" if row_index % 2 else "#fafcfd")
        parts.append(f'<rect x="{left}" y="{y}" width="{spec["width"] - 2 * margin}" height="{row_h}" fill="{fill}"/>')
        method_color = "#0f42a4" if method == "Ours" else "#846400" if method == "LaSComp" else "#182a38"
        method_weight = "700" if method == "Ours" else "400"
        parts.append(svg_text(method_x + 12, y + 31, method, 15, method_color, method_weight, "start"))
        for column_index in range(len(table["columns"])):
            for metric_index, metric in enumerate(METRICS):
                value = values[method][column_index][metric]
                text = "Pending" if value is None else f"{value:.2f}"
                x = groups_x + column_index * group_width + metric_index * metric_width
                color = "#0f42a4" if method == "Ours" else "#846400" if value is None else "#182a38"
                weight = "700" if method in best_cells(values, column_index, metric) else "400"
                parts.append(svg_text(x + metric_width * 0.5, y + 31, text, 13, color, weight))

    right = spec["width"] - margin
    bottom = body_y + len(METHODS) * row_h
    parts.append(f'<path d="M {left} {first_y} H {right} M {left} {second_y} H {right} M {left} {body_y} H {right} M {left} {bottom} H {right}" stroke="#263c4c" stroke-width="1.5" fill="none"/>')
    parts.append(f'<path d="M {groups_x} {first_y} V {bottom} M {right} {first_y} V {bottom}" stroke="#263c4c" stroke-width="1" fill="none"/>')
    for index in range(1, len(table["columns"])):
        x = groups_x + index * group_width
        parts.append(f'<path d="M {x} {first_y} V {bottom}" stroke="#c7d1d8" stroke-width="1" fill="none"/>')
    parts.append(f'<path d="M {method_x + method_width} {first_y} V {bottom}" stroke="#263c4c" stroke-width="1" fill="none"/>')
    parts.append(f'<path d="M {groups_x} {first_y + first_h} H {right}" stroke="#b9c6ce" stroke-width="1" fill="none"/>')
    for row_index in range(1, len(METHODS)):
        y = body_y + row_index * row_h
        parts.append(f'<path d="M {left} {y} H {right}" stroke="#d9e0e4" stroke-width="0.8" fill="none"/>')
    parts.append('</svg>')
    return "\n".join(parts)


def optional_pdf(spec, path):
    try:
        from reportlab.lib.colors import HexColor
        from reportlab.pdfgen import canvas
    except ImportError:
        return False

    factor = 0.75
    pdf = canvas.Canvas(str(path), pagesize=(spec["width"] * factor, spec["height"] * factor))

    def rectangle(x, y, width, height, color):
        pdf.setFillColor(HexColor(color))
        pdf.rect(x * factor, (spec["height"] - y - height) * factor,
                 width * factor, height * factor, fill=1, stroke=0)

    def text(x, y, value, size, color="#182a38", bold=False, anchor="middle"):
        pdf.setFillColor(HexColor(color))
        pdf.setFont("Times-Bold" if bold else "Times-Roman", size * factor)
        tx, ty = x * factor, (spec["height"] - y) * factor
        if anchor == "start":
            pdf.drawString(tx, ty, str(value))
        else:
            pdf.drawCentredString(tx, ty, str(value))

    table = spec["table"]
    margin, method_width = spec["margin"], spec["method_width"]
    metric_width, group_width = spec["metric_width"], spec["group_width"]
    table_top = spec["table_top"]
    first_h, second_h = spec["first_header_height"], spec["second_header_height"]
    row_h = spec["row_height"]
    left = margin
    groups_x = left + method_width
    body_y = table_top + first_h + second_h
    text(margin, 40, f"{spec['dataset']} comparison", 29, bold=True, anchor="start")
    text(margin, 63, "Observed-scan consistency. UCD x10^4 and UHD x10^2, lower is better.",
         15, "#526471", anchor="start")
    rectangle(left, table_top, spec["width"] - 2 * margin, first_h + second_h, "#edf3f7")
    text(left + method_width * 0.5, table_top + (first_h + second_h) * 0.5 + 5, "Method", 16, bold=True)
    for index, (_key, name) in enumerate(table["columns"]):
        x = groups_x + index * group_width
        text(x + group_width * 0.5, table_top + 26, name, 15, bold=True)
        for metric_index, label in enumerate(("UCD", "UHD")):
            text(x + (metric_index + 0.5) * metric_width, table_top + first_h + 22, label, 13, "#526471")
    for row_index, method in enumerate(METHODS):
        y = body_y + row_index * row_h
        fill = "#eef4ff" if method == "Ours" else "#fff8e7" if method == "LaSComp" else ("#ffffff" if row_index % 2 else "#fafcfd")
        rectangle(left, y, spec["width"] - 2 * margin, row_h, fill)
        method_color = "#0f42a4" if method == "Ours" else "#846400" if method == "LaSComp" else "#182a38"
        text(left + 12, y + 31, method, 15, method_color, method == "Ours", "start")
        for column_index in range(len(table["columns"])):
            for metric_index, metric in enumerate(METRICS):
                value = table["values"][method][column_index][metric]
                shown = "Pending" if value is None else f"{value:.2f}"
                x = groups_x + column_index * group_width + (metric_index + 0.5) * metric_width
                best = method in best_cells(table["values"], column_index, metric)
                color = "#0f42a4" if method == "Ours" else "#846400" if value is None else "#182a38"
                text(x, y + 31, shown, 13, color, best)

    right = spec["width"] - margin
    bottom = body_y + len(METHODS) * row_h
    pdf.setStrokeColor(HexColor("#263c4c"))
    pdf.setLineWidth(1)
    for y in (table_top, table_top + first_h, body_y, bottom):
        pdf.line(left * factor, (spec["height"] - y) * factor,
                 right * factor, (spec["height"] - y) * factor)
    boundaries = [groups_x, right, left + method_width]
    boundaries.extend(groups_x + i * group_width for i in range(1, len(table["columns"])))
    for x in boundaries:
        pdf.line(x * factor, (spec["height"] - table_top) * factor,
                 x * factor, (spec["height"] - bottom) * factor)
    pdf.setStrokeColor(HexColor("#d9e0e4"))
    pdf.setLineWidth(0.6)
    for row_index in range(1, len(METHODS)):
        y = body_y + row_index * row_h
        pdf.line(left * factor, (spec["height"] - y) * factor,
                 right * factor, (spec["height"] - y) * factor)
    pdf.save()
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--out", type=Path, help="Default is BUNDLE/comparison/table_figures")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate the metrics and dataset means without writing figures")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    try:
        prepared, csv_path, means_path = load_results(bundle)
    except Exception as error:
        print(f"TABLES_INVALID {type(error).__name__}: {error}")
        return 1

    pending = sum(
        value is None
        for table in prepared.values()
        for method_values in table["values"].values()
        for column in method_values
        for value in column.values()
    )
    if args.check_only:
        print(f"TABLES_VALID Redwood {len(prepared['Redwood']['columns']) - 1} scenes; "
              f"Synthetic {len(prepared['Synthetic']['columns']) - 1} scenes; "
              f"{pending} displayed metric cells pending")
        return 0

    output_dir = args.out.resolve() if args.out else bundle / "comparison" / "table_figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for dataset in DATASETS:
        spec = layout(dataset, prepared[dataset])
        stem = f"{dataset.lower()}_ucd_uhd"
        svg_path = output_dir / f"{stem}.svg"
        svg_path.write_text(render_svg(spec) + "\n", encoding="utf-8")
        pdf_path = output_dir / f"{stem}.pdf"
        pdf_created = optional_pdf(spec, pdf_path)
        outputs.append({
            "dataset": dataset,
            "scenes": [name for _key, name in prepared[dataset]["columns"][:-1]],
            "svg": svg_path.name,
            "svg_sha256": sha256(svg_path),
            "pdf": pdf_path.name if pdf_created else None,
            "size_px": [spec["width"], spec["height"]],
        })

    status = {
        "state": "pending" if pending else "complete",
        "metrics_csv": str(csv_path.relative_to(bundle)),
        "metrics_csv_sha256": sha256(csv_path),
        "dataset_means_json": str(means_path.relative_to(bundle)),
        "dataset_means_sha256": sha256(means_path),
        "methods": list(METHODS),
        "metrics": list(METRICS),
        "pending_metric_cells": pending,
        "figures": outputs,
    }
    (output_dir / "table_figures_manifest.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"TABLES_{status['state'].upper()} Redwood and Synthetic figures: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
