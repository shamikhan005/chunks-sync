"""Cache behavior across syncs, models, independent occurrences and failed writes."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from chunks_sync import sync
from chunks_sync.cache import EmbeddingCache
from test_core import MockVectorDB


def fingerprint(texts):
    return [[ord(t[0]) / 10, float(len(t))] for t in texts]


class EmbeddingCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.docs = root / "docs"
        self.docs.mkdir()
        self.path = self.docs / "first.txt"
        self.cache = root / "vectors.db"
        self.registry = root / "registry.db"
        self.db = MockVectorDB()
        self.embed = Mock(side_effect=fingerprint)

    def run_sync(self, model="test/v1", cached=True, **options):
        return sync(
            str(self.docs),
            self.db,
            self.embed,
            embedding_model=model,
            registry_path=str(self.registry),
            cache_path=self.cache if cached else None,
            verbose=False,
            **options,
        )

    def test_rename_preserves_vectors_and_replaces_ids(self):
        self.path.write_text("école café", encoding="utf-8")
        original = self.run_sync()
        old = self.db.vectors.copy()
        self.path.rename(self.docs / "renamed.txt")
        report = self.run_sync()
        self.assertEqual(self.embed.call_count, 1)
        self.assertTrue(old.keys().isdisjoint(self.db.vectors))
        self.assertEqual(list(old.values()), list(self.db.vectors.values()))
        self.assertEqual((report.cache_hits, report.new_chunks, report.deleted_chunks), (1, 1, 1))
        self.assertEqual((report.tokens_used, report.tokens_saved), (0, original.tokens_used))
        self.assertEqual(report.estimated_savings_usd, original.estimated_cost_usd)
        self.assertEqual(self.run_sync().cache_hits, 0)
        with closing(sqlite3.connect(self.registry)) as db:
            row = db.execute(
                "SELECT cache_hits FROM sync_runs WHERE run_id=?", (report.run_id,)
            ).fetchone()
            self.assertEqual(row, (1,))

    def test_two_documents_keep_separate_metadata_and_lifetimes(self):
        other = self.docs / "other.txt"
        for doc in (self.path, other):
            doc.write_text("shared text", encoding="utf-8")
        opts = {"metadata_fn": lambda p: {"owner": p.stem}}
        report = self.run_sync(**opts)
        self.embed.assert_called_once_with(["shared text"])
        self.assertEqual((report.embedding_inputs, report.cache_hits, report.new_chunks), (1, 1, 2))
        self.assertEqual({m["owner"] for m in self.db.metadata.values()}, {"first", "other"})
        self.path.unlink()
        self.assertEqual(self.run_sync(**opts).deleted_chunks, 1)
        self.assertEqual([m["owner"] for m in self.db.metadata.values()], ["other"])

    def test_repeated_text_and_mixed_hits_keep_order_and_token_counts(self):
        opts = {"chunk_size": 4, "overlap": 0}
        self.path.write_text("aaaabbbbaaaa", encoding="utf-8")
        first = self.run_sync(**opts)
        self.embed.assert_called_once_with(["aaaa", "bbbb"])
        self.assertEqual((first.tokens_used, first.tokens_saved), (2, 1))
        self.path.write_text("bbbbccccaaaa", encoding="utf-8")
        report = self.run_sync(**opts)
        self.assertEqual(self.embed.call_args.args[0], ["cccc"])
        self.assertEqual(list(self.db.vectors.values()), fingerprint(["bbbb", "cccc", "aaaa"]))
        self.assertEqual(
            (report.cache_hits, report.skipped_chunks, report.updated_chunks), (1, 1, 2)
        )
        self.assertEqual((report.tokens_used, report.tokens_saved), (1, 2))

    def test_model_identity_and_return_to_previous_version(self):
        self.path.write_text("unchanged", encoding="utf-8")
        self.run_sync()
        original = self.db.vectors.copy()
        self.embed.side_effect = lambda texts: [[99.0] for _ in texts]
        self.assertEqual(self.run_sync("test/v2").embedding_inputs, 1)
        self.assertNotEqual(self.db.vectors, original)
        self.assertEqual(self.run_sync().cache_hits, 1)
        self.assertEqual(self.db.vectors, original)
        self.assertEqual(self.embed.call_count, 2)

    def test_failed_embeddings_do_not_populate_cache(self):
        self.path.write_text("aaaabbbb", encoding="utf-8")
        opts = {"chunk_size": 4, "overlap": 0}
        for invalid in ([[1.0]], [[1.0], [float("nan")]], [[1.0], []], [[1.0], [1.0, 2.0]]):
            self.embed.side_effect = None
            self.embed.return_value = invalid
            with self.assertRaises(ValueError):
                self.run_sync(**opts)
            self.assertFalse(self.db.vectors)
        self.embed.side_effect = fingerprint
        self.assertEqual(self.run_sync(**opts).embedding_inputs, 2)

    def test_retry_after_adapter_failure_reuses_computed_vectors(self):
        self.path.write_text("retry", encoding="utf-8")
        with (
            patch.object(self.db, "upsert", side_effect=TimeoutError),
            self.assertRaises(TimeoutError),
        ):
            self.run_sync()
        self.assertEqual(self.run_sync().cache_hits, 1)
        self.embed.assert_called_once_with(["retry"])
        self.assertEqual(len(self.db.vectors), 1)

    def test_existing_registry_migrates_without_backfilling_or_reembedding(self):
        self.path.write_text("old data", encoding="utf-8")
        initial = self.run_sync(cached=False)
        self.assertFalse(self.cache.exists())
        with closing(sqlite3.connect(self.registry)) as db:
            db.execute("ALTER TABLE sync_runs DROP COLUMN cache_hits")
        self.assertEqual(self.run_sync().skipped_chunks, 1)
        with closing(sqlite3.connect(self.registry)) as db:
            row = db.execute(
                "SELECT cache_hits FROM sync_runs WHERE run_id=?", (initial.run_id,)
            ).fetchone()
            self.assertEqual(row, (0,))
        self.path.rename(self.docs / "renamed.txt")
        self.assertEqual(self.run_sync().embedding_inputs, 1)

    def test_lookup_across_sqlite_batches(self):
        texts = [f"document {i}" for i in range(1100)]
        with closing(EmbeddingCache(self.cache)) as cache:
            cache.resolve(texts, "test", self.embed)
            vectors, missing = cache.resolve(texts[::-1], "test", self.embed)
        self.assertEqual(missing, [])
        self.assertEqual(vectors, fingerprint(texts[::-1]))
        self.assertEqual(self.embed.call_count, 1)
