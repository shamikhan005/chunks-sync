import time
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

from .adapters import VectorDBAdapter
from .cache import EmbeddingCache
from .chunker import Chunk, ChunkStrategy
from .hasher import hash_chunk_id, hash_content, hash_metadata
from .loader import ChangeType, DocumentChange, scan_directory
from .registry import ChunkRecord, ChunkRegistry, SyncReport

_DEFAULT_COST_PER_1K_TOKENS = 0.00002

def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)

def sync(
    source: str,
    vector_db: VectorDBAdapter,
    embed_fn: Callable[[list[str]], list[list[float]]],
    embedding_model: str = "text-embedding-3-small",
    cost_per_1k_tokens: float = _DEFAULT_COST_PER_1K_TOKENS,
    chunk_size: int = 512,
    overlap: int = 64,
    registry_path: str = ".chunks_sync.db",
    metadata_fn: Callable | None = None,
    verbose: bool = True,
    *,
    cache_path: str | Path | None = None,
    chunk_strategy: ChunkStrategy = "fixed",
) -> SyncReport:
    """
    Sync a source directory to a vector DB incrementally.

    Re-embeds chunks when their content or model identifier changes.
    Automatically deletes chunks from documents that were removed.

    Args:
        source:          Directory path containing source documents.
        vector_db:       VectorDBAdapter instance (Pinecone, Qdrant, Weaviate).
        embed_fn:        Callable: list[str] -> list[list[float]].
                         Wrap your embedding API call here.
        embedding_model: Model identifier used to invalidate old embeddings.
        chunk_size:      Maximum characters per chunk.
        chunk_strategy:  "fixed" (default), "markdown" or "content_defined".
        overlap:         Overlap between consecutive chunks.
        registry_path:   Path to local SQLite registry file.
        metadata_fn:     Optional fn(Path) -> dict for per-doc metadata.
        verbose:         Print sync report after completion.
        cache_path:      Optional SQLite file for exact-text embedding reuse.
                         Use a distinct embedding_model per model revision and
                         preprocessing configuration. Entries persist after deletion.

    Returns:
        SyncReport with counts and cost estimates.
    """
    run_id = str(uuid.uuid4())
    started_at = time.time()

    with ExitStack() as stack:
        registry = ChunkRegistry(db_path=registry_path)
        stack.callback(registry.close)
        cache = None
        if cache_path is not None:
            cache = EmbeddingCache(cache_path)
            stack.callback(cache.close)
        registry.start_run(run_id)
        changes = scan_directory(
            directory=source, registry=registry, chunk_size=chunk_size,
            overlap=overlap, metadata_fn=metadata_fn, embedding_model=embedding_model,
            chunk_strategy=chunk_strategy,
        )
        report = _apply_changes(
            changes, registry, vector_db, embed_fn, embedding_model,
            cost_per_1k_tokens, run_id, started_at, cache,
        )
        registry.finish_run(run_id, report)

    if verbose:
        report.print()
    return report


def _apply_changes(
    changes: list[DocumentChange],
    registry: ChunkRegistry,
    vector_db: VectorDBAdapter,
    embed_fn: Callable[[list[str]], list[list[float]]],
    embedding_model: str,
    cost_per_1k_tokens: float,
    run_id: str,
    started_at: float,
    cache: EmbeddingCache | None,
) -> SyncReport:

    new_chunks = 0
    updated_chunks = 0
    deleted_chunks = 0
    skipped_chunks = 0
    cache_hits = 0
    tokens_used = 0
    tokens_saved = 0

    for change in changes:
        if change.change_type == ChangeType.DELETED:
            # Retain the active IDs until the adapter confirms deletion so a
            # transient failure can be retried by the next sync.
            chunk_ids = [r.chunk_id for r in registry.get_chunks_for_doc(change.doc_id)]
            if chunk_ids:
                vector_db.delete(chunk_ids)
                registry.mark_specific_chunks_deleted(chunk_ids)
                deleted_chunks += len(chunk_ids)
            continue

        if change.change_type == ChangeType.UNCHANGED:
            for chunk in change.chunks:
                tokens_saved += _estimate_tokens(chunk.text)
                skipped_chunks += 1
            continue

        if change.change_type == ChangeType.METADATA_ONLY:
            existing_records = registry.get_chunks_for_doc(change.doc_id)
            batch_records = []
            for record in existing_records:
                vector_db.patch_metadata(record.chunk_id, change.metadata)
                new_meta_hash = hash_metadata(change.metadata)
                batch_records.append(ChunkRecord(
                    chunk_id=record.chunk_id,
                    doc_id=record.doc_id,
                    source=change.doc_path,
                    content_hash=record.content_hash,
                    metadata_hash=new_meta_hash,
                    embedding_model=record.embedding_model,
                    active=True,
                    source_version=record.source_version,
                    last_synced=time.time(),
                ))
                tokens_saved += _estimate_tokens(
                    next((c.text for c in change.chunks
                          if hash_chunk_id(change.doc_id, c.index) == record.chunk_id),
                         "")
                )
                skipped_chunks += 1
            registry.upsert_chunks_batch(batch_records)
            continue

        existing_records = {
            r.chunk_id: r
            for r in registry.get_chunks_for_doc(change.doc_id)
        }

        chunks_to_upsert: list[Chunk] = []
        chunks_to_patch: list[Chunk] = []
        current_chunk_ids: set[str] = set()

        for chunk in change.chunks:
            chunk_id = hash_chunk_id(change.doc_id, chunk.index)
            current_chunk_ids.add(chunk_id)
            new_content_hash = hash_content(chunk.text)
            new_meta_hash = hash_metadata(change.metadata)
            existing = existing_records.get(chunk_id)

            if (
                existing is None
                or existing.content_hash != new_content_hash
                or existing.embedding_model != embedding_model
            ):
                chunks_to_upsert.append(chunk)
            elif existing.metadata_hash != new_meta_hash:
                chunks_to_patch.append(chunk)
            else:
                tokens_saved += _estimate_tokens(chunk.text)
                skipped_chunks += 1

        if chunks_to_upsert:
            texts = [chunk.text for chunk in chunks_to_upsert]
            if cache is None:
                inputs = texts
                vectors = embed_fn(inputs)
                if len(vectors) != len(texts):
                    raise ValueError(f"Expected {len(texts)} embeddings, got {len(vectors)}")
            else:
                vectors, inputs = cache.resolve(texts, embedding_model, embed_fn)
                cache_hits += len(texts) - len(inputs)
            input_tokens = sum(map(_estimate_tokens, inputs))
            tokens_used += input_tokens
            if len(inputs) < len(texts):
                tokens_saved += sum(map(_estimate_tokens, texts)) - input_tokens

            batch_records = []
            for chunk, vector in zip(chunks_to_upsert, vectors, strict=True):
                chunk_id = hash_chunk_id(change.doc_id, chunk.index)
                content_hash = hash_content(chunk.text)
                meta_hash = hash_metadata(change.metadata)

                vector_db.upsert(chunk_id, vector, {
                    **change.metadata,
                    "chunk_index": chunk.index,
                    "doc_id": change.doc_id,
                    "chunk_id": chunk_id,
                })

                is_update = chunk_id in existing_records
                batch_records.append(ChunkRecord(
                    chunk_id=chunk_id,
                    doc_id=change.doc_id,
                    source=change.doc_path,
                    content_hash=content_hash,
                    metadata_hash=meta_hash,
                    embedding_model=embedding_model,
                    active=True,
                    source_version=(
                        existing_records[chunk_id].source_version + 1
                        if is_update else 1
                    ),
                    last_synced=time.time(),
                ))

                if is_update:
                    updated_chunks += 1
                else:
                    new_chunks += 1

            registry.upsert_chunks_batch(batch_records)

        if chunks_to_patch:
            patch_records = []
            for chunk in chunks_to_patch:
                chunk_id = hash_chunk_id(change.doc_id, chunk.index)
                vector_db.patch_metadata(chunk_id, change.metadata)
                meta_hash = hash_metadata(change.metadata)
                existing = existing_records[chunk_id]
                patch_records.append(ChunkRecord(
                    chunk_id=chunk_id,
                    doc_id=change.doc_id,
                    source=change.doc_path,
                    content_hash=existing.content_hash,
                    metadata_hash=meta_hash,
                    embedding_model=embedding_model,
                    active=True,
                    source_version=existing.source_version,
                    last_synced=time.time(),
                ))
                tokens_saved += _estimate_tokens(chunk.text)
                skipped_chunks += 1
            registry.upsert_chunks_batch(patch_records)

        removed_ids = list(set(existing_records.keys()) - current_chunk_ids)
        if removed_ids:
            vector_db.delete(removed_ids)
            registry.mark_specific_chunks_deleted(removed_ids)
            deleted_chunks += len(removed_ids)

    total_chunks = new_chunks + updated_chunks + skipped_chunks
    cost = (tokens_used / 1000) * cost_per_1k_tokens
    savings = (tokens_saved / 1000) * cost_per_1k_tokens

    report = SyncReport(
        run_id=run_id,
        total_chunks=total_chunks,
        new_chunks=new_chunks,
        updated_chunks=updated_chunks,
        deleted_chunks=deleted_chunks,
        skipped_chunks=skipped_chunks,
        tokens_used=tokens_used,
        tokens_saved=tokens_saved,
        estimated_cost_usd=cost,
        estimated_savings_usd=savings,
        duration_seconds=time.time() - started_at,
        cache_hits=cache_hits,
    )

    return report
