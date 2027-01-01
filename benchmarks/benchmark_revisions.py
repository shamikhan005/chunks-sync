"""Replay pinned public revisions in order, checking every incremental state."""

import argparse
import csv
import tempfile
from collections import defaultdict
from pathlib import Path

if __package__:
    from .benchmark_edits import STRATEGIES, Probe, differences, sync
    from .revision_sources import HERE, histories, load_history
else:
    from benchmark_edits import STRATEGIES, Probe, differences, sync
    from revision_sources import HERE, histories, load_history

METRICS = (
    "inputs",
    "characters",
    "estimated_tokens",
    "calls",
    "hits",
    "upserts",
    "deleted_ids",
    "patches",
    "rebuild_inputs",
    "rebuild_characters",
)


def replay(rows, texts, strategy):
    """Compare cache off/on to one fresh, uncached reference for each revision."""
    events = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        docs = root / "docs"
        docs.mkdir()
        path = docs / "source.txt"
        live = {False: Probe(), True: Probe()}
        seen = set()
        for step, (row, text) in enumerate(zip(rows, texts, strict=True)):
            path.write_text(text, encoding="utf-8", newline="")
            opts = {
                "source": str(docs),
                "embedding_model": "mock-sha256",
                "chunk_strategy": strategy,
                "chunk_size": 512,
                "overlap": 64,
                "cost_per_1k_tokens": 0,
                "verbose": False,
            }
            clean = Probe()
            sync(**opts, vector_db=clean, embed_fn=clean.embed, registry_path=":memory:")
            for cached, probe in live.items():
                probe.reset()
                report = sync(
                    **opts,
                    vector_db=probe,
                    embed_fn=probe.embed,
                    registry_path=str(root / f"registry-{cached}.db"),
                    cache_path=root / "cache.db" if cached else None,
                )
                diff = differences(probe.rows, clean.rows)
                if any(diff.values()) or probe.inputs != report.embedding_inputs:
                    raise ValueError(
                        f"{row['document']} at {row['revision']}, {strategy}, cache={cached}: "
                        f"{diff}, observed {probe.inputs}, reported {report.embedding_inputs}"
                    )
                events.append(
                    {
                        "source": row["source"],
                        "document": row["document"],
                        "strategy": strategy,
                        "cache": cached,
                        "step": step,
                        "revision": row["revision"],
                        "seen_before": row["sha256"] in seen,
                        "inputs": probe.inputs,
                        "characters": probe.characters,
                        "estimated_tokens": report.tokens_used,
                        "calls": probe.calls,
                        "hits": report.cache_hits,
                        "upserts": probe.upserts,
                        "deleted_ids": probe.deleted,
                        "patches": probe.patches,
                        "rebuild_inputs": clean.inputs,
                        "rebuild_characters": clean.characters,
                    }
                )
            seen.add(row["sha256"])
    return events


def summarize(events, keys):
    groups = defaultdict(list)
    for event in events:
        groups[tuple(event[key] for key in keys)].append(event)
    result = []
    for group, records in groups.items():
        edits = [r for r in records if r["step"]]
        cold = [r for r in records if not r["step"]]
        result.append(
            {
                **dict(zip(keys, group, strict=True)),
                "documents": len(cold),
                "edits": len(edits),
                "initial_chunks": sum(r["rebuild_inputs"] for r in cold),
                "initial_inputs": sum(r["inputs"] for r in cold),
                "initial_characters": sum(r["characters"] for r in cold),
                "previously_seen_edits": sum(r["seen_before"] for r in edits),
                "zero_input_edits": sum(r["inputs"] == 0 for r in edits),
                **{key: sum(r[key] for r in edits) for key in METRICS},
            }
        )
    return result


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def tradeoff(summary):
    """Plot both metrics from the same set of post-initial revisions."""
    cached = [r for r in summary if r["cache"]]
    totals = {
        strategy: {
            key: sum(r[key] for r in cached if r["strategy"] == strategy)
            for key in ("inputs", "upserts")
        }
        for strategy in STRATEGIES
    }
    edits = sum(r["edits"] for r in cached if r["strategy"] == "fixed")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 277" role="img">',
        "<title>Embedding inputs and vector upserts with caching enabled</title>",
        '<rect width="840" height="277" rx="10" fill="#f6f8fb"/>',
        '<g font-family="sans-serif" fill="#132e43" font-size="14">',
        f'<text x="24" y="33" font-size="20" font-weight="bold">Work across {edits} document edits</text>',
        '<text x="24" y="57">Caching enabled · Initial indexing excluded · Each column has its own scale</text>',
    ]
    for i, strategy in enumerate(STRATEGIES):
        name = strategy.replace("_", " ").capitalize()
        svg.append(f'<text x="24" y="{135 + i * 51}">{name}</text>')
    for x, metric, title, color in [
        (185, "inputs", "Embedding inputs", "#00786a"),
        (515, "upserts", "Vector upserts", "#28599e"),
    ]:
        peak = max(1, *(values[metric] for values in totals.values()))
        svg.append(f'<text x="{x}" y="96" font-weight="bold">{title}</text>')
        for i, values in enumerate(totals.values()):
            value = values[metric]
            width = round(219 * value / peak, 2)
            y = 119 + 51 * i
            svg.append(f'<rect x="{x}" y="{y}" width="219" height="20" rx="3" fill="#e1e8f1"/>')
            svg.append(f'<rect x="{x}" y="{y}" width="{width}" height="20" rx="3" fill="{color}"/>')
            svg.append(f'<text x="{x + 290}" y="{y + 15}" text-anchor="end">{value:,}</text>')
    return "\n".join([*svg, "</g></svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch missing pinned snapshots")
    parser.add_argument("--out", type=Path, default=HERE / "results/revisions")
    args = parser.parse_args()
    events = []
    for (kind, name), rows in histories().items():
        print(f"{kind}: {name}", flush=True)
        texts = load_history(rows, download=args.download)
        for strategy in STRATEGIES:
            events.extend(replay(rows, texts, strategy))
    summary = summarize(events, ["source", "strategy", "cache"])
    documents = summarize(events, ["source", "document", "strategy", "cache"])
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / "events.csv", events)
    write_csv(args.out / "documents.csv", documents)
    write_csv(args.out / "summary.csv", summary)
    (args.out / "tradeoff.svg").write_text(tradeoff(summary), encoding="utf-8")
    print(f"{len(events)} states matched fresh indexes, including initial syncs.")
    for r in summary:
        print(
            "{source:10} {strategy:16} cache={cache!s:5} {inputs:6} inputs {upserts:6} upserts".format(
                **r
            )
        )


if __name__ == "__main__":
    main()
