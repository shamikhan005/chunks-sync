# Integration notes

Start with the [complete sync example](../README.md#connect-an-index).
The examples below replace individual parts of that setup.

## Vector databases

| Adapter | Constructor | Client package |
|---|---|---|
| Pinecone | `PineconeAdapter(index, namespace="guides")` | `pinecone` |
| Qdrant | `QdrantAdapter(client, collection_name="guides")` | `qdrant-client` |
| Weaviate | `WeaviateAdapter(client, class_name="Guide")` | `weaviate-client` |

Pinecone is a base dependency. Optional extras include `qdrant`, `weaviate`
and `pdf`. For example, from a local checkout run
`python -m pip install ".[qdrant,pdf]"`. The [Pinecone validation](../PINECONE_VALIDATION.md)
covers a hosted index. Before relying on another backend, check its ID format
and update behavior with a disposable collection. The registry emits
16-character hexadecimal IDs. Backends requiring UUIDs need a consistent
mapping for all three operations.

A [custom adapter](../chunks_sync/adapters.py) implements
`upsert(chunk_id, vector, metadata)`, `patch_metadata(chunk_id, metadata)`
and `delete(chunk_ids)`. See [MemoryIndex](../examples/local_demo.py) for a
minimal example. Upserts receive the vector and metadata. Keep the source
documents available if you need to recover chunk text at query time.

## Embedding functions

Supply a callable accepting a list of strings and returning one list of floats
per input, in the same order. Handle provider batch limits inside the callable.
Use a distinct `embedding_model` for each revision, dimension and preprocessing
configuration. Pass that name to `sync()` along with the matching `embed_fn`.

### Local sentence transformer

Install `sentence-transformers`. The first load downloads the model if needed.

```python
from sentence_transformers import SentenceTransformer

model = "BAAI/bge-large-en-v1.5"
encoder = SentenceTransformer(model)


def embed(texts):
    return encoder.encode(texts).tolist()
```

### Cohere

Install `cohere` and set `COHERE_API_KEY` in the environment.

```python
import os

import cohere

model = "embed-english-v3.0"
client = cohere.Client(os.environ["COHERE_API_KEY"])


def embed(texts):
    return client.embed(texts=texts, model=model, input_type="search_document").embeddings
```

## Document metadata

Pass a callable as `metadata_fn` on every run. The loader adds the source,
filename and path. The engine adds `doc_id`, `chunk_id` and `chunk_index`.
Avoid overriding these fields.

```python
from pathlib import Path


def metadata(path: Path) -> dict:
    return {"team": path.parent.name, "audience": "internal"}
```

When only the audience changes, sync patches the existing vectors. Enforce
access rules in your retrieval layer. Check how your adapter handles removed
metadata keys, since a patch can merge fields into the existing record.

## State and retention

- **Registry.** Keep one persistent SQLite registry per source and target
  pair. It tracks active chunk IDs, content and metadata hashes, model IDs,
  source versions and sync times. Use one writer at a time. If the remote
  index is reset, start with a new registry so unchanged files are reindexed.
- **Cache.** Set `cache_path` to a separate SQLite file. The key combines the
  model identifier with a SHA-256 digest of the exact text. Use deterministic,
  text-only embeddings. Enabling caching later only fills the cache for new
  embedding requests. A rename changes IDs even if every vector can be reused.
- **Retention.** The cache grows with unique inputs and retains vectors after
  source deletion. Keep separate files for separate trust boundaries and protect
  them like the source data. Stop syncs before removing the dedicated cache file.
  The registry can still skip unchanged chunks after a cache reset.
- **Model changes.** Changing the model identifier triggers a refresh. Changing
  the function alone is invisible to the registry. Use an index compatible
  with the new dimensions and a separate registry for a new destination.

## Read a sync report

`embedding_inputs` counts individual texts passed to the embedding function.
`cache_hits` counts upserts that reused an embedding, including duplicates in
one batch. Together they equal `new_chunks + updated_chunks`. Metadata-only
patches count toward `skipped_chunks` because they skip embedding.

The engine estimates tokens from character counts at roughly four characters
per token. Set `cost_per_1k_tokens` to your rate or use `0.0` for local inference.
The dollar estimates omit storage, database traffic and any local compute costs.
