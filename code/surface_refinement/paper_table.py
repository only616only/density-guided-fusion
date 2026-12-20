"""Write two paper-format tables from independently measured scan distances."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

METHODS = ("PoinTr", "GenPC", "ComPC", "Ours")
METRICS = ("UCD_x10000", "UHD_x100")


@lru_cache
def font(size, bold=False):
    suffix = " Bold" if bold else ""
    path = Path("/System/Library/Fonts/Supplemental") / ("Times New Roman" + suffix + ".ttf")
    return ImageFont.truetype(str(path) if path.is_file() else ("DejaVuSerif" + ("-Bold" if bold else "") + ".ttf"), size)


def columns(rows, dataset):
    rows = [row for row in rows if row["dataset"] == dataset]
    yield from ((row["scene"], {m: [float(row[f"{m} {v}"]) for v in METRICS] for m in METHODS}) for row in rows)
    yield "Average", {m: [mean(float(row[f"{m} {v}"]) for row in rows) for v in METRICS] for m in METHODS}


def cell_parts(values, method):
    for i, val in enumerate(values[method]):
        best = min(pair[i] for pair in values.values())
        yield f"{val:.2f}", val <= best + 1e-10


def render(groups, path):
    width, height = 3100, 1170
    paper = Image.new("RGB", (width, height), "white")
    canvas = ImageDraw.Draw(paper)
    ink, blue = "#142434", "#154997"
    margin = 57
    label_width = 200

    def text(x, y, value, size, bold=False, anchor="mm", color=ink):
        canvas.text((x, y), value, font=font(size, bold), anchor=anchor, fill=color)

    for index, (dataset, data) in enumerate(groups, start=1):
        y = 64 + (index - 1) * 566
        title = f"Table {index}. Observed-scan consistency on {dataset}."
        text(margin, y, title, 55, anchor="lm")
        caption_x = margin
        for token, exponent in (("UCD ×10", False), ("4", True), (" / UHD ×10", False), ("2", True),
                                (" (lower is better). Bold marks the lowest unrounded value.", False)):
            size = 30 if exponent else 43
            text(caption_x, y + (50 if exponent else 62), token, size, anchor="lm")
            caption_x += canvas.textlength(token, font=font(size))
        top = y + 113
        row_height = 75
        cell_width = (width - 2 * margin - label_width) / len(data)
        canvas.line((margin, top, width - margin, top), fill=ink, width=5)
        text(margin + 7, top + row_height / 2, "Method", 45, bold=True, anchor="lm")
        for j, (scene, _) in enumerate(data):
            x = margin + label_width + cell_width * (j + 0.5)
            text(x, top + row_height / 2, scene, 43, bold=scene == "Average")
        for i, method in enumerate(METHODS):
            row = top + row_height * (i + 1)
            if i == 0 or method == "Ours":
                canvas.line((margin, row, width - margin, row), fill=ink, width=2)
            highlight = blue if method == "Ours" else ink
            text(margin + 7, row + row_height / 2, method, 45, bold=method == "Ours", anchor="lm", color=highlight)
            for j, (_, values) in enumerate(data):
                x = margin + label_width + cell_width * (j + 0.5)
                style = [*cell_parts(values, method)]
                tokens = [style[0], (" / ", False), style[1]]
                lengths = [canvas.textlength(t, font=font(44, is_best)) for t, is_best in tokens]
                x -= sum(lengths) / 2
                for (value, best), length in zip(tokens, lengths):
                    text(x, row + row_height / 2, value, 44, bold=best, anchor="lm", color=highlight)
                    x += length
        bottom = top + row_height * 5
        canvas.line((margin, bottom, width - margin, bottom), fill=ink, width=5)
    paper.save(path, dpi=(300, 300), compress_level=5)


def latex(groups, path):
    lines = ["% Requires booktabs, graphicx and xcolor.",
             r"\providecommand{\UpdatedValue}[1]{\textcolor[rgb]{0.08,0.29,0.59}{#1}}"]
    for dataset, data in groups:
        lines += [r"\begin{table*}[t]", r"\centering",
                  rf"\caption{{Observed-scan consistency on {dataset}. Values are UCD $\times 10^4$ / UHD $\times 10^2$. Bold marks the lowest unrounded value.}}",
                  r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}l" + "c" * len(data) + "@{}}",
                  r"\toprule", "Method & " + " & ".join(name for name, _ in data) + r" \\", r"\midrule"]
        for method in METHODS:
            if method == "Ours":
                lines.append(r"\midrule")
            cells = []
            for _, values in data:
                parts = []
                for text, best in cell_parts(values, method):
                    if method == "Ours":
                        text = r"\UpdatedValue{" + text + "}"
                    if best:
                        text = r"\textbf{" + text + "}"
                    parts.append(text)
                cells.append("/".join(parts))
            lines.append((r"\textbf{Ours}" if method == "Ours" else method) + " & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.table.open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    groups = [(dataset, list(columns(rows, dataset))) for dataset in ("Redwood", "Synthetic")]
    assert [len(group) for _, group in groups] == [9, 11]
    args.out.mkdir(exist_ok=True, parents=True)
    render(groups, args.out / "主表_18场景.png")
    latex(groups, args.out / "四方法_18场景.tex")


if __name__ == "__main__":
    main()
