"""Boundary invariants and sync integration for edit-resilient chunking."""

import random
import tempfile
import unittest
from pathlib import Path

from chunks_sync import sync
from chunks_sync.chunker import STRATEGIES, _anchor, chunk_text
from test_core import MockVectorDB, mock_embed


class ChunkBoundaryTests(unittest.TestCase):
    def test_fixed_is_default_and_preserves_known_offsets(self):
        text = "alpha beta gamma delta"
        chunks = chunk_text(text, 12, 2)
        self.assertEqual(chunks, chunk_text(text, 12, 2, strategy="fixed"))
        self.assertEqual([(c.char_start, c.char_end) for c in chunks], [(0, 10), (8, 16), (14, 22)])

    def test_markdown_resets_overlap_and_preserves_global_offsets(self):
        sections = ["Intro\r\n", "# Heading\r\n" + "body " * 70 + "\r\n", "  ## Next\r\nend"]
        text = "".join(sections)
        chunks = chunk_text(text, 120, 20, strategy="markdown")
        self.assertGreater(len(chunks), len(sections))
        for section in sections[1:]:
            boundary = text.index(section)
            self.assertIn(boundary, [c.char_start for c in chunks])
            self.assertFalse(any(c.char_start < boundary < c.char_end for c in chunks))

    def test_headings_in_code_do_not_split_sections(self):
        text = (
            "# Start\n````python\n# comment\n```\n## still code\n````\n"
            "~~~\n## also code\n  ~~~~\n#tag\n    ## indented\n####### invalid\n"
            "### Real\n```\n# unclosed\n"
        )
        chunks = chunk_text(text, strategy="markdown")
        self.assertEqual([c.char_start for c in chunks], [0, text.index("### Real")])

    def test_no_headings_matches_fixed(self):
        text = "Continuous prose with no headings.\n\n" * 90
        self.assertEqual(chunk_text(text), chunk_text(text, strategy="markdown"))

    def test_rolling_scores_match_independent_window_evaluation(self):
        rng = random.Random(17)
        text = "".join(rng.choices("a基😃 bcd", k=600))

        def score(end):
            value = 0
            for char in text[max(0, end - 32) : end]:
                value = (value * 1_000_003 + ord(char)) % (1 << 64)
            return (not text[end - 1].isspace(), value, -end)

        for start in (1, 15, 31, 32, 33, 220, 350):
            self.assertEqual(
                _anchor(text, start, start + 152), min(range(start, start + 153), key=score)
            )

    def test_all_chunkers_cover_non_whitespace_and_respect_size(self):
        rng = random.Random(23)
        for strategy in STRATEGIES:
            for size in (1, 7, 32, 101, 512):
                for overlap in {0, size // 3, size - 1}:
                    text = "# abc\n\n" + "".join(rng.choices("α文🐼 abc\t", k=170)) + "\n## Z\n"
                    chunks = chunk_text(text, size, overlap, strategy=strategy)
                    self.assertEqual(chunks, chunk_text(text, size, overlap, strategy=strategy))
                    covered = set()
                    previous_start = -1
                    for idx, chunk in enumerate(chunks):
                        lo, hi = chunk.char_start, chunk.char_end
                        self.assertGreater(lo, previous_start)
                        previous_start = lo
                        self.assertEqual(chunk.index, idx)
                        self.assertTrue(0 <= lo < hi <= len(text) and hi - lo <= size)
                        self.assertEqual(text[lo:hi].strip(), chunk.text)
                        self.assertTrue(chunk.text)
                        covered.update(range(lo, hi))
                    self.assertFalse(
                        any(i not in covered and not c.isspace() for i, c in enumerate(text))
                    )
            self.assertEqual(chunk_text(" \t\n", strategy=strategy), [])

    def test_repeat_input_uses_rightmost_tie(self):
        chunks = chunk_text("x" * 600, strategy="content_defined")
        self.assertEqual([(c.char_start, c.char_end) for c in chunks], [(0, 512), (448, 600)])


class ChunkStrategySyncTests(unittest.TestCase):
    def test_switching_strategies_reconciles_existing_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "guide.md"
            path.write_text(
                "# One\n" + "word " * 105 + "\n## Two\ncontent\n### Three\nlast", encoding="utf-8"
            )
            live = MockVectorDB()
            for strategy in (*STRATEGIES, "fixed"):
                opts = {
                    "source": tmp,
                    "embed_fn": mock_embed,
                    "chunk_strategy": strategy,
                    "verbose": False,
                }
                sync(
                    **opts,
                    vector_db=live,
                    registry_path=str(root / "live.db"),
                    cache_path=root / "cache.db",
                )
                clean = MockVectorDB()
                sync(**opts, vector_db=clean, registry_path=":memory:")
                self.assertEqual(live.vectors, clean.vectors)
                self.assertEqual(live.metadata, clean.metadata)

    def test_invalid_strategy_does_not_delete_missing_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "guide.md"
            path.write_text("data", encoding="utf-8")
            live = MockVectorDB()
            opts = {
                "source": tmp,
                "embed_fn": mock_embed,
                "vector_db": live,
                "registry_path": str(root / "live.db"),
                "verbose": False,
            }
            sync(**opts)
            path.unlink()
            with self.assertRaises(ValueError):
                sync(**opts, chunk_strategy="typo")
            self.assertTrue(live.vectors)
            self.assertEqual(sync(**opts).deleted_chunks, 1)
