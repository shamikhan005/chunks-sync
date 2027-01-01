"""Compare all strategies with and without reuse on exactly the same edits."""

import argparse
import json
from pathlib import Path
from statistics import mean

if __package__:
    from .benchmark_edits import INSERT, ROOT, STRATEGIES, benchmark, trial
else:
    from benchmark_edits import INSERT, ROOT, STRATEGIES, benchmark, trial


def check(row):
    if any(row[key] for key in ("stale", "missing", "wrong")):
        raise ValueError(f"Index differs from a clean rebuild: {row}")


def compare(original, repeats):
    offsets = [len(original) * i // 20 for i in range(21)]
    modes = []
    for strategy in STRATEGIES:
        for cached in (False, True):
            data = benchmark(original, repeats, cached, strategy)
            rows = data["rows"]
            for row in rows:
                check(row)
            mode = {
                "strategy": strategy,
                "cache": cached,
                "starting_chunks": rows[0]["before"],
                "starting_chars_embedded": rows[0]["initial_chars"],
                "inputs_by_edit": {r["case"]: r["embedding_inputs"] for r in rows},
                "total_inputs": sum(r["embedding_inputs"] for r in rows),
                "total_embedded_chars": sum(r["embedded_chars"] for r in rows),
                "total_upserts": sum(r["upserts"] for r in rows),
                "total_deleted_ids": sum(r["deleted_ids"] for r in rows),
            }
            if cached:
                # Each insertion starts over with a new, independently warmed cache.
                counts = []
                for offset in offsets:
                    result, _ = trial(original, offset, True, strategy)
                    check(result)
                    counts.append(result["embedding_inputs"])
                mode["sweep_inputs"] = counts
                mode["mean_sweep_inputs"] = round(mean(counts), 2)
            modes.append(mode)
    return {
        "document": data["document"],
        "text_sha256": data["text_sha256"],
        "chunk_size": data["chunk_size"],
        "overlap": data["overlap"],
        "insert_chars": len(INSERT),
        "repeats_per_edit": repeats,
        "sweep_offsets": offsets,
        "modes": modes,
    }


def chart(data):
    """Plot the 21 independent insertions, with the same axes across strategies."""
    modes = [mode for mode in data["modes"] if mode["cache"]]
    peak = max(max(m["sweep_inputs"]) for m in modes)
    ceiling = max(5, ((peak + 4) // 5) * 5)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 365" role="img">',
        "<title>Embedding inputs by insertion position with warm caches</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#19324a">',
        '<text x="30" y="32" font-size="21" font-weight="bold">Embedding inputs by insertion position</text>',
        '<text x="30" y="56">65 characters inserted into the same document with a warm cache</text>',
    ]
    for tick in range(6):
        y = 300 - tick * 37
        svg.append(f'<path d="M60 {y}H760" stroke="#dce4ea"/>')
        svg.append(f'<text x="47" y="{y + 4}" text-anchor="end">{tick * ceiling // 5}</text>')
    for i in range(5):
        svg.append(f'<text x="{60 + 175 * i}" y="325" text-anchor="middle">{25 * i}%</text>')
    svg.append('<text x="410" y="349" text-anchor="middle">Position in document</text>')
    colors = {"fixed": "#26599f", "markdown": "#00735d", "content_defined": "#c24c16"}
    for j, mode in enumerate(modes):
        color = colors[mode["strategy"]]
        label = mode["strategy"].replace("_", " ").capitalize()
        x = 32 + j * 242
        svg.append(f'<rect x="{x}" y="79" width="17" height="4" fill="{color}"/>')
        svg.append(f'<text x="{x + 24}" y="86">{label} (mean {mode["mean_sweep_inputs"]})</text>')
        points = [
            (60 + i * 35, 300 - 185 * n / ceiling) for i, n in enumerate(mode["sweep_inputs"])
        ]
        coords = " ".join(f"{a},{b:g}" for a, b in points)
        svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{coords}"/>')
        for a, b in points:
            svg.append(f'<circle cx="{a}" cy="{b:g}" r="3" fill="{color}"/>')
    return "\n".join([*svg, "</g></svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks/results/chunking")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    original = (ROOT / "benchmarks/fixtures/guide.md").read_text(encoding="utf-8")
    data = compare(original, args.repeats)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (args.out / "insertions.svg").write_text(chart(data), encoding="utf-8")
    for mode in data["modes"]:
        print(
            "{strategy:16} cache={cache!s:5}  {total_inputs:3} inputs  {total_upserts:3} upserts".format(
                **mode
            )
        )
    print("All comparisons matched uncached rebuilds.")


if __name__ == "__main__":
    main()
