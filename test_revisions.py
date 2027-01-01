"""Offline checks for the pinned revision benchmark."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks import benchmark_revisions as bench
from benchmarks import revision_sources as sources


def snapshot(number, text, source="wikipedia"):
    return {
        "source": source,
        "document": "Example" if source == "wikipedia" else "owner/repo/doc.md",
        "revision": str(number) if source == "wikipedia" else f"{number:040x}",
        "utc": f"2026-01-{number:02}T00:00:00Z",
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


class RevisionTests(unittest.TestCase):
    def test_corpus_is_complete_and_ordered(self):
        groups = sources.histories()
        for kind in ("wikipedia", "github"):
            self.assertEqual(sum(src == kind for src, _ in groups), 10)
        for revisions in groups.values():
            self.assertEqual(len(revisions), 11)
            stamps = [row["utc"] for row in revisions]
            self.assertEqual(stamps, sorted(stamps))
            self.assertLessEqual(stamps[-1], "2026-12-31T23:59:59Z")

    def test_revert_uses_earlier_vector_and_excludes_initial_work(self):
        texts = ["first version", "next version", "first version"]
        rows = [snapshot(i, text) for i, text in enumerate(texts, 1)]
        events = bench.replay(rows, texts, "fixed")
        uncached, cached = bench.summarize(events, ["cache"])
        self.assertEqual(uncached["inputs"], 2)
        self.assertEqual(cached["inputs"], 1)
        self.assertEqual(cached["hits"], 1)
        self.assertEqual(cached["previously_seen_edits"], 1)
        self.assertEqual(cached["edits"], 2)
        self.assertEqual(cached["initial_inputs"], 1)
        self.assertEqual(cached["upserts"], 2)
        self.assertEqual(cached["rebuild_inputs"], 2)

    def test_missing_and_corrupt_snapshots_fail_closed(self):
        rows = [snapshot(1, "test", "github")]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sources, "_get", return_value=b"incorrect") as get,
        ):
            directory = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                sources.load_history(rows, directory)
            get.assert_not_called()
            with self.assertRaisesRegex(ValueError, "Checksum"):
                sources.load_history(rows, directory, download=True)
            self.assertFalse(list(directory.iterdir()))
            get.return_value = b"test"
            self.assertEqual(sources.load_history(rows, directory, download=True), ["test"])
            (directory / rows[0]["sha256"]).write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                sources.load_history(rows, directory)

    def test_wiki_reorders_by_manifest_and_can_replay_offline(self):
        texts = ["alpha", "βeta"]
        rows = [snapshot(i, text) for i, text in enumerate(texts, 1)]
        revisions = [
            {"revid": i, "slots": {"main": {"content": text}}} for i, text in enumerate(texts, 1)
        ]
        reply = {"query": {"pages": [{"revisions": revisions[::-1]}]}}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sources, "_get", return_value=json.dumps(reply).encode()) as get,
            patch.object(sources.time, "sleep"),
        ):
            self.assertEqual(sources.load_history(rows, Path(tmp), download=True), texts)
            self.assertEqual(sources.load_history(rows, Path(tmp)), texts)
            get.assert_called_once()

    def test_a_wrong_vector_fails_the_comparison(self):
        real = bench.sync

        def broken(**kwargs):
            report = real(**kwargs)
            if kwargs.get("cache_path"):
                next(iter(kwargs["vector_db"].rows.values()))[0].clear()
            return report

        with (
            patch.object(bench, "sync", side_effect=broken),
            self.assertRaisesRegex(ValueError, "wrong"),
        ):
            bench.replay([snapshot(1, "content")], ["content"], "fixed")
