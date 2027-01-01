"""Compare incremental sync to clean rebuilds after independent document edits."""

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chunks_sync import sync
from chunks_sync.adapters import VectorDBAdapter
from chunks_sync.chunker import STRATEGIES

INSERT = "This project supports incremental updates to a retrieval index.\n\n"
SCENARIOS = (
    "No change",
    "Append",
    "Insert at top",
    "Insert in middle",
    "Delete paragraph",
    "Reorder sections",
    "Rename",
    "Duplicate",
    "Metadata only",
    "Delete file",
    "Empty file",
)


class Probe(VectorDBAdapter):
    """Record actual embedding inputs, function calls and vector operations."""

    def __init__(self):
        self.rows = {}
        self.reset()

    def reset(self):
        self.calls = self.inputs = self.characters = 0
        self.upserts = self.patches = self.delete_calls = self.deleted = 0

    def embed(self, texts):
        self.calls += 1
        self.inputs += len(texts)
        self.characters += sum(map(len, texts))
        # Text fingerprints let us detect wrong vector contents on an existing ID.
        return [list(map(float, hashlib.sha256(t.encode()).digest())) for t in texts]

    def upsert(self, chunk_id, vector, metadata):
        self.upserts += 1
        self.rows[chunk_id] = (vector, metadata.copy())

    def patch_metadata(self, chunk_id, metadata):
        self.patches += 1
        self.rows[chunk_id][1].update(metadata)

    def delete(self, chunk_ids):
        self.delete_calls += 1
        self.deleted += len(chunk_ids)
        for cid in chunk_ids:
            self.rows.pop(cid, None)


def edit(path, case):
    """Apply one edit to the original Markdown document. Return its access label."""
    text = path.read_text(encoding="utf-8")
    if isinstance(case, int):
        path.write_text(text[:case] + INSERT + text[case:], encoding="utf-8")
        return "public"
    if case == "Metadata only":
        return "restricted"
    if case == "Rename":
        path.rename(path.with_name("renamed.md"))
    elif case == "Duplicate":
        path.with_name("copy.md").write_text(text, encoding="utf-8")
    elif case == "Delete file":
        path.unlink()
    elif case == "Empty file":
        path.write_text("", encoding="utf-8")
    elif case == "Delete paragraph":
        blocks = text.split("\n\n")
        del blocks[2]
        path.write_text("\n\n".join(blocks), encoding="utf-8")
    elif case == "Reorder sections":
        intro, first, second, rest = text.split("\n## ", 3)
        path.write_text(f"{intro}\n## {second}\n## {first}\n## {rest}", encoding="utf-8")
    elif case != "No change":
        middle = text.index("\n\n", len(text) // 2) + 2
        at = {"Append": len(text), "Insert at top": 0, "Insert in middle": middle}[case]
        path.write_text(text[:at] + INSERT + text[at:], encoding="utf-8")
    return "public"


def differences(actual, expected):
    common = actual.keys() & expected.keys()
    return {
        "stale": len(actual.keys() - expected.keys()),
        "missing": len(expected.keys() - actual.keys()),
        "wrong": sum(actual[key] != expected[key] for key in common),
    }


def trial(original, case, cached, strategy="fixed"):
    with tempfile.TemporaryDirectory() as tmp:
        docs = Path(tmp) / "docs"
        docs.mkdir()
        path = docs / "guide.md"
        path.write_text(original, encoding="utf-8")

        def run(probe, registry, access, use_cache=False):
            return sync(
                source=str(docs),
                vector_db=probe,
                embed_fn=probe.embed,
                embedding_model="mock-sha256",
                cost_per_1k_tokens=0,
                registry_path=str(Path(tmp) / registry),
                chunk_size=512,
                chunk_strategy=strategy,
                overlap=64,
                metadata_fn=lambda _: {"access": access},
                verbose=False,
                cache_path=Path(tmp) / "vectors.db" if use_cache else None,
            )

        live = Probe()
        run(live, "live.db", "public", cached)
        before = len(live.rows)
        initial_chars = live.characters
        live.reset()
        access = edit(path, case)
        start = time.perf_counter()
        report = run(live, "live.db", access, cached)
        elapsed_ms = (time.perf_counter() - start) * 1000

        # Reuse the exact source path (it participates in IDs and metadata).
        clean = Probe()
        run(clean, "clean.db", access)
        if report.embedding_inputs != live.inputs:
            raise ValueError(f"Incorrect embedding count for {case}")
        result = {
            "case": case,
            "before": before,
            "initial_chars": initial_chars,
            "rebuild_inputs": clean.inputs,
            "embedding_inputs": live.inputs,
            "cache_hits": report.cache_hits,
            "embed_fn_calls": live.calls,
            "embedded_chars": live.characters,
            "estimated_tokens": report.tokens_used,
            "upserts": live.upserts,
            "patches": live.patches,
            "delete_calls": live.delete_calls,
            "deleted_ids": live.deleted,
            **differences(live.rows, clean.rows),
        }
        return result, elapsed_ms


def benchmark(original, repeats, cached, strategy="fixed"):
    rows = []
    for case in SCENARIOS:
        runs = [trial(original, case, cached, strategy) for _ in range(repeats)]
        row = runs[0][0]
        if any(other != row for other, _ in runs):
            raise ValueError(f"Inconsistent operation counts for {case}")
        row["median_ms"] = round(statistics.median(ms for _, ms in runs), 3)
        rows.append(row)
    return {
        "document": "benchmarks/fixtures/guide.md",
        "cache_enabled": cached,
        "chunk_strategy": strategy,
        "text_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "chunk_size": 512,
        "overlap": 64,
        "insert_chars": len(INSERT),
        "repeats": repeats,
        "rows": rows,
    }


def chart(rows):
    """Render a dependency-free SVG with an explicit correctness column."""
    peak = max(1, *(r[k] for r in rows for k in ("embedding_inputs", "rebuild_inputs")))
    height = 118 + len(rows) * 38
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 {height}" role="img">',
        "<title>Embedding inputs per independent edit and index comparison</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="14" fill="#183041">',
        '<text x="20" y="32" font-size="20" font-weight="bold">Embedding inputs per edit</text>',
        '<rect x="20" y="48" width="14" height="12" fill="#08796c"/>',
        '<text x="40" y="59">Incremental</text>',
        '<rect x="145" y="48" width="14" height="12" fill="#b0c3d9"/>',
        '<text x="165" y="59">Clean rebuild</text>',
        '<text x="588" y="59" font-weight="bold">Index check</text>',
    ]
    for i, row in enumerate(rows):
        y = 80 + i * 38
        svg.append(f'<text x="20" y="{y + 16}">{escape(row["case"])}</text>')
        for offset, key, color in [
            (0, "embedding_inputs", "#08796c"),
            (13, "rebuild_inputs", "#b0c3d9"),
        ]:
            value = row[key]
            width = round(350 * value / peak)
            svg.append(
                f'<rect x="180" y="{y + offset}" width="{width}" height="10" fill="{color}"/>'
            )
            svg.append(f'<text x="536" y="{y + offset + 10}" font-size="12">{value}</text>')
        errors = sum(row[k] for k in ("stale", "missing", "wrong"))
        label = f"{errors} discrepancies" if errors else "Match"
        color = "#ac321e" if errors else "#245763"
        svg.append(f'<text x="588" y="{y + 16}" fill="{color}">{label}</text>')
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=STRATEGIES, default="fixed")
    parser.add_argument("--cache", action="store_true", help="warm a fresh cache for each trial")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks/results/edits")
    parser.add_argument("--check", action="store_true", help="exit 1 on an index mismatch")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    fixture = ROOT / "benchmarks/fixtures/guide.md"
    data = benchmark(fixture.read_text(encoding="utf-8"), args.repeats, args.cache, args.strategy)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "edits.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (args.out / "edits.svg").write_text(chart(data["rows"]), encoding="utf-8")
    failures = 0
    for row in data["rows"]:
        errors = sum(row[k] for k in ("stale", "missing", "wrong"))
        failures += int(errors > 0)
        print(
            "{case:20} {embedding_inputs:2} inputs, {cache_hits:2} hits, {embed_fn_calls:2} calls, "
            "{median_ms:7.3f} ms".format(**row),
            f"| {errors} index discrepancies",
        )
    print(f"{failures} of {len(data['rows'])} cases differ from a clean rebuild")
    return int(args.check and failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
