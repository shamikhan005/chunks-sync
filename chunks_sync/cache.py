"""Optional persistent storage for deterministic, text-only embeddings."""

import hashlib
import math
import sqlite3
import struct
from collections.abc import Callable
from pathlib import Path


class EmbeddingCache:
    """One connection per sync. Only model IDs, text digests and vectors persist."""

    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(path)
        try:
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    model TEXT NOT NULL,
                    digest BLOB NOT NULL,
                    vector BLOB NOT NULL,
                    PRIMARY KEY (model, digest)
                ) WITHOUT ROWID
            """)
        except Exception:
            self.close()
            raise

    def close(self):
        self.db.close()

    def resolve(
        self,
        texts: list[str],
        model: str,
        embed: Callable[[list[str]], list[list[float]]],
    ) -> tuple[list[list[float]], list[str]]:
        """Return one vector per occurrence and exactly the inputs sent to embed."""
        keys = {text: hashlib.sha256(text.encode()).digest() for text in dict.fromkeys(texts)}
        digests = list(keys.values())
        found = {}
        # Keep each query under SQLite's older 999-parameter limit.
        for start in range(0, len(digests), 900):
            batch = digests[start : start + 900]
            placeholders = ",".join("?" for _ in batch)
            rows = self.db.execute(
                f"SELECT digest, vector FROM embedding_cache WHERE model = ? AND digest IN ({placeholders})",
                (model, *batch),
            )
            for digest, blob in rows:
                found[digest] = struct.unpack(f"<{len(blob) // 8}d", blob)

        missing = [text for text, digest in keys.items() if digest not in found]
        if missing:
            vectors = embed(missing)
            if len(vectors) != len(missing):
                raise ValueError(f"Expected {len(missing)} embeddings, got {len(vectors)}")
            pending = []
            for text, vector in zip(missing, vectors, strict=True):
                values = tuple(map(float, vector))
                if not values or not all(map(math.isfinite, values)):
                    raise ValueError("Expected a non-empty embedding with finite values")
                digest = keys[text]
                found[digest] = values
                # Little-endian binary64 preserves Python floats across restarts.
                pending.append((model, digest, struct.pack(f"<{len(values)}d", *values)))
            previous = self.db.execute(
                "SELECT length(vector) FROM embedding_cache WHERE model = ? LIMIT 1",
                (model,),
            ).fetchone()
            sizes = {len(blob) for _, _, blob in pending}
            if previous:
                sizes.add(previous[0])
            if len(sizes) != 1:
                raise ValueError("Inconsistent embedding dimensions for the same model")
            with self.db:
                self.db.executemany(
                    "INSERT OR IGNORE INTO embedding_cache (model, digest, vector) VALUES (?, ?, ?)",
                    pending,
                )

        # Give each adapter call an independent vector, even for duplicate text.
        return [list(found[keys[text]]) for text in texts], missing
