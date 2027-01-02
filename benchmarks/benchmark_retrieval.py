"""Evaluate answer-span retrieval with real MiniLM embeddings and exact search."""

import argparse
import csv
import json
import tempfile
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .benchmark_edits import STRATEGIES, Probe, differences, sync
    from .retrieval_model import DATA, HERE, MODEL_ID, MiniLM, prepare
    from .revision_sources import histories, load_history
else:
    from benchmark_edits import STRATEGIES, Probe, differences, sync
    from retrieval_model import DATA, HERE, MODEL_ID, MiniLM, prepare
    from revision_sources import histories, load_history

from chunks_sync.cache import EmbeddingCache
from chunks_sync.chunker import chunk_text


@dataclass(frozen=True)
class Question:
    document: str
    text: str
    spans: tuple[tuple[int, int], ...]


def squad(articles):
    """Join paragraphs in source order and translate paragraph-local labels."""
    docs = {}
    questions = []
    for article in articles:
        name = article["title"]
        parts = []
        offset = 0
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            parts.append(context)
            for qa in paragraph["qas"]:
                spans = set()
                for answer in qa["answers"]:
                    start = answer["answer_start"]
                    end = start + len(answer["text"])
                    if end <= start or context[start:end] != answer["text"]:
                        raise ValueError(f"Invalid answer offset in {name}")
                    spans.add((offset + start, offset + end))
                if not spans:
                    raise ValueError(f"Missing answers for {name}")
                questions.append(Question(name, qa["question"], tuple(sorted(spans))))
            offset += len(context) + 2
        if name in docs:
            raise ValueError(f"Duplicate article {name}")
        docs[name] = ["\n\n".join(parts)]
    return docs, questions


def github(download):
    docs = {}
    versions = {}
    for (source, name), rows in histories().items():
        if source == "github":
            versions[name] = rows[-1]["revision"]
            docs[name] = [
                t.replace("\r\n", "\n").replace("\r", "\n")
                for t in load_history(rows, download=download)
            ]
    questions = []
    with (HERE / "retrieval/github_queries.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        for row in csv.DictReader(file):
            name = row["document"]
            start, end = int(row["start"]), int(row["end"])
            if versions[name] != row["revision"] or not 0 <= start < end <= len(
                docs[name][-1]
            ):
                raise ValueError(f"Invalid passage label in {name}")
            questions.append(Question(name, row["question"], ((start, end),)))
    return docs, questions


def precompute(texts, features, encoder):
    """Memoize expensive model outputs independently of the system under test."""
    ordered = sorted(set(texts), key=lambda t: (len(t), t))
    for start in range(0, len(ordered), 256):
        features.resolve(ordered[start : start + 256], MODEL_ID, encoder)
        if start % 2048 == 0:
            print(
                f"  features {min(start + 256, len(ordered))}/{len(ordered)}",
                flush=True,
            )


def lookup(features, texts):
    def missing(_):
        raise ValueError("Missing precomputed vectors")

    return features.resolve(texts, MODEL_ID, missing)[0]


def replay(versions, strategy, embed):
    """Use a separate sync cache per history. Never count the feature store as a hit."""
    live = Probe()
    edit_inputs = edit_upserts = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        docs = root / "docs"
        docs.mkdir()
        for step, text in enumerate(versions):
            (docs / "source.txt").write_text(text, encoding="utf-8", newline="")
            opts = {
                "source": str(docs),
                "embed_fn": embed,
                "embedding_model": MODEL_ID,
                "cost_per_1k_tokens": 0,
                "chunk_strategy": strategy,
                "chunk_size": 512,
                "overlap": 64,
                "verbose": False,
            }
            report = sync(
                **opts,
                vector_db=live,
                registry_path=str(root / "registry.db"),
                cache_path=root / "cache.db",
            )
            if step:
                edit_inputs += report.embedding_inputs
                edit_upserts += report.new_chunks + report.updated_chunks
            clean = Probe()
            sync(**opts, vector_db=clean, registry_path=":memory:")
            diff = differences(live.rows, clean.rows)
            if any(diff.values()):
                raise ValueError(f"Mismatch at {strategy} revision {step}: {diff}")
        ordered = sorted(live.rows.values(), key=lambda item: item[1]["chunk_index"])
        return [v for v, _ in ordered], edit_inputs, edit_upserts


def visible_span(text, chunk, encoding):
    """Translate offsets relative to a stripped tokenized chunk back to its source."""
    start = text.index(chunk.text, chunk.char_start, chunk.char_end)
    length = len(chunk.text)
    if encoding.overflowing:
        length = max(end for _, end in encoding.offsets)
    return start, start + length


def gold_chunks(question, spans):
    """Require a complete annotated span in the correct source, including after truncation."""
    return {
        idx
        for idx, lo, hi in spans.get(question.document, ())
        if any(lo <= start and end <= hi for start, end in question.spans)
    }


def score(order, relevant):
    """Macro Recall@10, hit@10, full reciprocal rank and answer coverage."""
    if not relevant:
        return (0.0, 0.0, 0.0, 0.0)
    hits = len(relevant.intersection(order[:10]))
    rank = next(i for i, idx in enumerate(order, 1) if idx in relevant)
    return hits / len(relevant), float(hits > 0), 1 / rank, 1.0


def evaluate(docs, questions, query_vectors, strategy, features, encoder):
    import numpy as np

    spans = defaultdict(list)
    vectors = []
    truncated = edit_inputs = edit_upserts = 0
    for name, versions in docs.items():
        live, inputs, upserts = replay(
            versions, strategy, lambda texts: lookup(features, texts)
        )
        edit_inputs += inputs
        edit_upserts += upserts
        text = versions[-1]
        chunks = chunk_text(text, strategy=strategy)
        encoded = encoder.tokenizer.encode_batch([c.text for c in chunks])
        for chunk, encoding, vector in zip(chunks, encoded, live, strict=True):
            start, end = visible_span(text, chunk, encoding)
            truncated += int(bool(encoding.overflowing))
            spans[name].append((len(vectors), start, end))
            vectors.append(vector)

    matrix = np.asarray(vectors, dtype=np.float32)
    results = []
    for start in range(0, len(questions), 128):
        # L2-normalized vectors. Stable ties use source order, then chunk index.
        sims = query_vectors[start : start + 128] @ matrix.T
        ranks = np.argsort(-sims, axis=1, kind="stable")
        for q, order in zip(questions[start : start + 128], ranks, strict=True):
            results.append(score(order.tolist(), gold_chunks(q, spans)))
    values = np.asarray(results)
    return {
        "chunks": len(matrix),
        "truncated_chunks": truncated,
        "edit_inputs": edit_inputs,
        "edit_upserts": edit_upserts,
        "recall_at_10": float(values[:, 0].mean()),
        "hit_at_10": float(values[:, 1].mean()),
        "mrr": float(values[:, 2].mean()),
        "covered_questions": int(values[:, 3].sum()),
    }, values


def paired_intervals(questions, changes):
    """Resample whole source articles, keeping both systems' scores paired."""
    import numpy as np

    groups = defaultdict(list)
    for i, q in enumerate(questions):
        groups[q.document].append(i)
    sums = np.array([changes[ids, :3].sum(axis=0) for ids in groups.values()])
    counts = np.array([len(ids) for ids in groups.values()])
    rng = np.random.default_rng(42)
    ids = rng.integers(len(counts), size=(5000, len(counts)))
    samples = sums[ids].sum(axis=1) / counts[ids].sum(axis=1)[:, None]
    return dict(
        zip(
            ("recall_at_10", "hit_at_10", "mrr"),
            np.quantile(samples, [0.025, 0.975], axis=0).T.tolist(),
            strict=True,
        )
    )


def run(name, docs, questions, features, encoder):
    import numpy as np

    print(f"{name}: {len(docs)} documents, {len(questions)} questions", flush=True)
    queries = [q.text for q in questions]
    precompute(queries, features, encoder)
    query_vectors = np.asarray(lookup(features, queries), dtype=np.float32)
    precompute(
        (
            c.text
            for s in STRATEGIES
            for versions in docs.values()
            for text in versions
            for c in chunk_text(text, strategy=s)
        ),
        features,
        encoder,
    )
    report = {
        "documents": len(docs),
        "questions": len(questions),
        "snapshots_per_strategy": sum(map(len, docs.values())),
        "strategies": {},
    }
    for strategy in STRATEGIES:
        row, values = evaluate(
            docs, questions, query_vectors, strategy, features, encoder
        )
        if strategy == "fixed":
            baseline = values
        elif name == "squad":
            row["paired_95pct_delta_vs_fixed"] = paired_intervals(
                questions, values - baseline
            )
        if name == "github":
            # List positions correspond to the data rows of github_queries.csv.
            row["first_relevant_ranks"] = [
                round(1 / rr) if rr else None for rr in values[:, 2]
            ]
        report["strategies"][strategy] = row
        print(strategy, row, flush=True)
    return report


def check_replay(report):
    """The encoder must not change the amount of work scheduled by sync."""
    with (HERE / "revisions/summary.csv").open(encoding="utf-8", newline="") as file:
        expected = {
            r["strategy"]: (int(r["inputs"]), int(r["upserts"]))
            for r in csv.DictReader(file)
            if r["source"] == "github" and r["cache"] == "True"
        }
    observed = {
        strategy: (row["edit_inputs"], row["edit_upserts"])
        for strategy, row in report["strategies"].items()
    }
    if observed != expected:
        raise ValueError(
            f"GitHub replay differs from recorded work: {observed} vs {expected}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing model and data files"
    )
    parser.add_argument("--out", type=Path, default=HERE / "results/retrieval")
    args = parser.parse_args()
    prepare(args.download)
    encoder = MiniLM()
    articles = json.loads((DATA / "dev-v1.1.json").read_bytes())["data"]
    report = {"model": MODEL_ID, "chunk_size": 512, "overlap": 64}
    with closing(EmbeddingCache(DATA / "features.db")) as features:
        report["squad"] = run("squad", *squad(articles), features, encoder)
        report["github"] = run("github", *github(args.download), features, encoder)
    check_replay(report["github"])
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
