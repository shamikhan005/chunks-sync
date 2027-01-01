"""Regression tests for invalidation and failed writes."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from chunks_sync import sync
from test_core import MockVectorDB, mock_embed


class SyncRecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.doc = self.root / "doc.md"
        self.original = "A sentence about incremental sync. " * 45
        self.doc.write_text(self.original, encoding="utf-8")
        self.db = MockVectorDB()

    def sync(self, embed_fn=mock_embed, **kwargs):
        return sync(
            source=str(self.root),
            vector_db=self.db,
            embed_fn=embed_fn,
            registry_path=str(self.root / "registry.db"),
            verbose=False,
            **kwargs,
        )

    def test_empty_and_restore(self):
        for empty in ("", " \n\t"):
            count = self.sync().new_chunks
            self.assertGreater(count, 1)
            self.doc.write_text(empty, encoding="utf-8")
            self.assertEqual(self.sync().deleted_chunks, count)
            self.assertFalse(self.db.vectors)
            self.assertEqual(self.sync().deleted_chunks, 0)
            self.doc.write_text(self.original, encoding="utf-8")
        self.assertEqual(self.sync().new_chunks, count)

    def test_delete_failure_is_retried(self):
        count = self.sync().new_chunks
        self.doc.unlink()
        with (
            patch.object(self.db, "delete", side_effect=TimeoutError),
            self.assertRaises(TimeoutError),
        ):
            self.sync()
        self.assertEqual(self.sync().deleted_chunks, count)
        self.assertFalse(self.db.vectors)

    def test_model_change_with_metadata(self):
        count = self.sync(embedding_model="old").new_chunks
        opts = {"embedding_model": "new", "metadata_fn": lambda _: {"owner": "team"}}
        report = self.sync(lambda texts: [[42.0] for _ in texts], **opts)
        self.assertEqual(report.updated_chunks, count)
        self.assertEqual(list(self.db.vectors.values()), [[42.0]] * count)
        self.assertEqual(self.sync(**opts).skipped_chunks, count)

    def test_wrong_batch_size_rejected_before_upserts(self):
        for delta in (-1, 1):
            with self.subTest(delta=delta):
                with self.assertRaises(ValueError):
                    self.sync(lambda texts, delta=delta: [[1.0]] * (len(texts) + delta))
                self.assertFalse(self.db.upsert_calls)
        self.assertGreater(self.sync().new_chunks, 1)
