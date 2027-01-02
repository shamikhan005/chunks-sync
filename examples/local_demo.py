"""Run with python -m examples.local_demo from the repository root."""

from pathlib import Path
from tempfile import TemporaryDirectory

from chunks_sync import sync
from chunks_sync.adapters import VectorDBAdapter


class MemoryIndex(VectorDBAdapter):
    """Small in-memory index for inspecting writes without a database server."""

    def __init__(self):
        self.rows = {}
        self.patches = 0

    def upsert(self, chunk_id, vector, metadata):
        self.rows[chunk_id] = (vector, metadata.copy())

    def patch_metadata(self, chunk_id, metadata):
        self.rows[chunk_id][1].update(metadata)
        self.patches += 1

    def delete(self, chunk_ids):
        for chunk_id in chunk_ids:
            self.rows.pop(chunk_id, None)


def embed(texts):
    """Two word counts make the vectors easy to inspect. For demonstration only."""
    return [[float(text.count(word)) for word in ("install", "sync")] for text in texts]


def demo(root: Path):
    docs = root / "docs"
    docs.mkdir()
    guide = docs / "guide.md"
    index = MemoryIndex()
    install = "# Setup\nRun the install script.\n"
    usage = "# Usage\nRun sync after an edit.\n"

    def step(label, audience="team"):
        before = index.patches
        report = sync(
            source=str(docs),
            vector_db=index,
            embed_fn=embed,
            embedding_model="demo-word-counts-v1",
            chunk_strategy="markdown",
            registry_path=str(root / "registry.db"),
            cache_path=root / "cache.db",
            metadata_fn=lambda path: {"audience": audience},
            cost_per_1k_tokens=0,
            verbose=False,
        )
        print(
            f"{label:14} {report.embedding_inputs:6} {report.cache_hits:6}"
            f" {report.new_chunks + report.updated_chunks:8}"
            f" {index.patches - before:8} {report.deleted_chunks:8}"
        )

    print("Step           Inputs   Hits  Upserts  Patches  Deletes")
    guide.write_text(install + usage, encoding="utf-8")
    step("First sync")
    step("No change")
    guide.write_text(usage + install, encoding="utf-8")
    step("Swap sections")
    guide.write_text(usage + install + "Then run sync.\n", encoding="utf-8")
    step("Edit setup")
    step("New audience", audience="public")
    guide.unlink()
    step("Delete file")


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        demo(Path(temp))
