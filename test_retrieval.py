"""Offline tests for retrieval labels, ranking and incremental replay."""

import csv
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks import benchmark_retrieval as bench
from benchmarks.revision_sources import histories
from chunks_sync.chunker import chunk_text


class RetrievalTests(unittest.TestCase):
    def test_translates_paragraph_offsets_and_deduplicates_annotations(self):
        answer = {"answer_start": 2, "text": "tea"}
        articles = [
            {
                "title": "Cafe",
                "paragraphs": [
                    {"context": "Café", "qas": []},
                    {
                        "context": "A tea",
                        "qas": [
                            {"question": "What drink?", "answers": [answer, answer]}
                        ],
                    },
                ],
            }
        ]
        docs, questions = bench.squad(articles)
        self.assertEqual(docs["Cafe"][0], "Café\n\nA tea")
        self.assertEqual(questions[0].spans, ((8, 11),))
        answer["answer_start"] = 1
        with self.assertRaises(ValueError):
            bench.squad(articles)

    def test_full_visible_span_in_correct_document_only(self):
        q = bench.Question("a", "?", ((5, 9), (11, 18)))
        spans = {
            "a": [(0, 0, 8), (1, 4, 9), (2, 5, 18), (3, 12, 19)],
            "b": [(4, 0, 100)],
        }
        self.assertEqual(bench.gold_chunks(q, spans), {1, 2})

    def test_recall_differs_from_hit_rate_and_mrr_uses_full_ranking(self):
        order = list(range(20))
        self.assertEqual(bench.score(order, {3, 10}), (0.5, 1.0, 0.25, 1.0))
        self.assertEqual(bench.score(order, {10}), (0.0, 0.0, 1 / 11, 1.0))
        self.assertEqual(bench.score(order, set()), (0.0, 0.0, 0.0, 0.0))

    def test_git_labels_reference_latest_versions(self):
        tips = {
            name: rows[-1]["revision"]
            for (kind, name), rows in histories().items()
            if kind == "github"
        }
        with (Path(__file__).parent / "benchmarks/retrieval/github_queries.csv").open(
            encoding="utf-8"
        ) as f:
            labels = list(csv.DictReader(f))
        self.assertEqual({row["document"] for row in labels}, set(tips))
        self.assertEqual(len({row["question"] for row in labels}), 30)
        for row in labels:
            self.assertEqual(row["revision"], tips[row["document"]])
            self.assertTrue(0 <= int(row["start"]) < int(row["end"]))

    def test_revision_replay_uses_previous_vectors_on_revert(self):
        def embed(texts):
            return [[float(ord(t[0]))] for t in texts]

        for strategy in bench.STRATEGIES:
            vectors, edits, upserts = bench.replay(["a", "b", "a"], strategy, embed)
            self.assertEqual(vectors, [[97.0]])
            self.assertEqual(edits, 1)
            self.assertEqual(upserts, 2)

    def test_wrong_index_is_detected_before_scoring(self):
        with (
            patch.object(bench, "differences", return_value={"wrong": 1}),
            self.assertRaisesRegex(ValueError, "Mismatch"),
        ):
            bench.replay(["abc"], "fixed", lambda texts: [[1.0] for _ in texts])

    def test_visible_span_handles_trim_and_token_limit(self):
        text = "   身 abc xyz  "
        (chunk,) = chunk_text(text)
        encoding = SimpleNamespace(
            overflowing=[1], offsets=[(0, 0), (0, 1), (2, 5), (0, 0)]
        )
        self.assertEqual(bench.visible_span(text, chunk, encoding), (3, 8))
        encoding.overflowing = []
        self.assertEqual(bench.visible_span(text, chunk, encoding), (3, 12))

    def test_detects_divergence_from_phase_four_counts(self):
        with self.assertRaisesRegex(ValueError, "GitHub replay differs"):
            bench.check_replay({"strategies": {}})
