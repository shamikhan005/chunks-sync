"""Render the two report figures from checked-in measurements, offline."""

import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "docs"
INK, MUTED, RULE = "#142e42", "#485e71", "#d6e0e6"
TEAL, SKY = "#007566", "#a8c8ec"


def figure(title, subtitle, description):
    root = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 920 336", role="img"
    )
    ET.SubElement(root, "title").text = title
    ET.SubElement(root, "desc").text = description
    rect(root, 0, 0, 920, 336, "#f7fafc", 14)
    label(root, 30, 42, title, size=24, bold=True)
    label(root, 30, 71, subtitle, color=MUTED)
    return root


def rect(root, x, y, w, h, fill, radius=0):
    ET.SubElement(
        root,
        "rect",
        x=str(x),
        y=str(y),
        width=str(w),
        height=str(h),
        fill=fill,
        rx=str(radius),
    )


def label(root, x, y, text, *, size=16, color=INK, bold=False, anchor="start"):
    ET.SubElement(
        root,
        "text",
        x=str(x),
        y=str(y),
        fill=color,
        **{
            "font-family": "Arial, sans-serif",
            "font-size": str(size),
            "font-weight": "bold" if bold else "normal",
            "text-anchor": anchor,
        },
    ).text = text


def save(root, filename):
    ET.indent(root)
    (OUT / filename).write_text(
        ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8", newline="\n"
    )


def writes():
    with (HERE / "revisions/summary.csv").open(encoding="utf-8", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["cache"] == "True"]
    strategies = ("fixed", "markdown", "content_defined")
    totals = [
        [
            sum(int(row[k]) for row in rows if row["strategy"] == s)
            for k in ("inputs", "hits", "upserts")
        ]
        for s in strategies
    ]
    chart = figure(
        "Where the vectors came from",
        "200 edits across 20 documents  ·  Cache enabled  ·  Initial indexing excluded",
        "Each bar shows the total upserts, split into new embedding inputs and cache hits.",
    )
    for x, color, text in [(198, TEAL, "Embedding inputs"), (412, SKY, "Cache hits")]:
        rect(chart, x, 98, 15, 15, color, 2)
        label(chart, x + 23, 111, text, bold=True)
    label(chart, 886, 111, "Upserts", bold=True, anchor="end")
    scale = 565 / max(row[2] for row in totals)
    for i, (s, (inputs, hits, total)) in enumerate(
        zip(strategies, totals, strict=True)
    ):
        if inputs + hits != total:
            raise ValueError(f"Inconsistent upsert count for {s}")
        y = 133 + 58 * i
        label(chart, 30, y + 24, s.replace("_", "-").capitalize(), bold=True)
        end = round(total * scale)
        split = round(inputs * scale)
        rect(chart, 198, y, end, 36, SKY)
        rect(chart, 198, y, split, 36, TEAL)
        # Label narrow segments outside the bar so counts stay readable.
        if split < 64:
            label(
                chart,
                198 + split // 2,
                y + 57,
                f"{inputs:,}",
                anchor="middle",
                bold=True,
            )
            rect(chart, 198 + split // 2, y + 36, 1, 7, TEAL)
        else:
            label(
                chart,
                198 + split // 2,
                y + 24,
                f"{inputs:,}",
                color="white",
                anchor="middle",
                bold=True,
            )
        label(chart, 198 + (split + end) // 2, y + 24, f"{hits:,}", anchor="middle")
        label(chart, 886, y + 24, f"{total:,}", anchor="end", bold=True)
    save(chart, "upserts.svg")


def retrieval():
    data = json.loads((HERE / "retrieval/metrics.json").read_text(encoding="utf-8"))
    squad = data["squad"]
    scores = squad["strategies"]
    cdc = scores["content_defined"]
    chart = figure(
        "Retrieval change relative to fixed chunking",
        f"Content-defined minus fixed  ·  {squad['questions']:,} SQuAD questions  ·  MiniLM",
        "Dots show observed differences. Lines show paired 95% intervals from article resampling.",
    )

    def x(value):
        return round(594 + 12000 * value)

    for tick in (-0.03, -0.02, -0.01, 0, 0.01):
        rect(
            chart,
            x(tick),
            125,
            2 if tick == 0 else 1,
            151,
            MUTED if tick == 0 else RULE,
        )
        label(chart, x(tick), 112, f"{tick:.2f}", anchor="middle", color=MUTED)
    label(chart, 886, 112, "Difference", anchor="end", bold=True)
    for i, (metric, name) in enumerate(
        [("recall_at_10", "Recall@10"), ("hit_at_10", "Hit@10"), ("mrr", "MRR")]
    ):
        y = 149 + 51 * i
        delta = cdc[metric] - scores["fixed"][metric]
        lo, hi = cdc["paired_95pct_delta_vs_fixed"][metric]
        label(chart, 30, y + 6, name, bold=True)
        rect(chart, x(lo), y - 2, x(hi) - x(lo), 4, TEAL)
        for value in (lo, hi):
            rect(chart, x(value) - 1, y - 8, 2, 16, TEAL)
        ET.SubElement(
            chart,
            "circle",
            cx=str(x(delta)),
            cy=str(y),
            r="8",
            fill=INK,
            stroke="white",
        )
        label(chart, 886, y + 6, f"{delta:+.4f}", anchor="end", bold=True)
    label(
        chart,
        30,
        312,
        "Dots show score differences. Lines show paired 95% intervals across articles.",
        color=MUTED,
    )
    save(chart, "retrieval.svg")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    writes()
    retrieval()
