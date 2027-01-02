# chunks-sync

Incremental synchronization for RAG pipelines.

Most RAG ingestion pipelines re-embed every document whenever a file changes, even if only one paragraph was edited. At scale, this wastes significant compute and API budget.

`chunks-sync` maintains a local **chunk registry** and only re-embeds the chunks whose content actually changed. Deletions propagate automatically. Permission changes update vector metadata without re-embedding anything.

## install

```bash
pip install git+https://github.com/shamikhan005/chunks-sync.git

# with uv
uv add git+https://github.com/shamikhan005/chunks-sync.git
```

Vector DB extras:

```bash
pip install "chunks-sync[pinecone]"   # Pinecone
pip install "chunks-sync[qdrant]"     # Qdrant
pip install "chunks-sync[weaviate]"   # Weaviate
pip install "chunks-sync[all]"        # all adapters
```

## quickstart

```python
from chunks_sync import sync
from chunks_sync.adapters import PineconeAdapter
import pinecone
import openai
 
pc = pinecone.Pinecone(api_key="YOUR_KEY")
index = pc.Index("your-index")
adapter = PineconeAdapter(index)
 
client = openai.OpenAI()
 
def embed(texts: list[str]) -> list[list[float]]:
    response = client.embeddings.create(
        input=texts,
        model="text-embedding-3-small"
    )
    return [r.embedding for r in response.data]
 
# First run — ingests everything
report = sync(source="./docs", vector_db=adapter, embed_fn=embed)
 
# Edit a file, run again — only changed chunks are re-embedded
report = sync(source="./docs", vector_db=adapter, embed_fn=embed)
```

## reuse embeddings across edits

Set `cache_path` on the first sync and each subsequent sync to reuse identical
chunk text across files, renames, repeated paragraphs and revisions.

```python
report = sync(
    source="./docs",
    vector_db=adapter,
    embed_fn=embed,
    embedding_model="text-embedding-3-small",
    cache_path=".chunks_embeddings.db",
)
print(report.embedding_inputs, report.cache_hits)
```

Caching is off by default. It works with deterministic embeddings that depend
only on the input text and model settings. The cache key pairs a SHA-256 digest
of the exact input with `embedding_model`. Include the model revision, output
dimensions and preprocessing version in that identifier whenever they can vary.
Enabling caching on an existing registry fills it as new inputs are embedded.
Unchanged chunks are skipped and do not backfill the cache.

Each occurrence keeps its own vector ID, path, position and permissions.
`embedding_inputs` counts texts sent to the embedder. `cache_hits` counts upserts
that reused a vector, including repeated text in one batch. Skipped chunks count
separately. A cached rename still requires new vector writes and old ID deletion.

**Storage and retention.** Use a dedicated SQLite file per trust boundary, separate
from the registry. It stores model IDs, digests and vectors. Entries survive
source deletion and grow with unique inputs. Protect the file like the source
data. To clear it, stop syncs and remove the dedicated cache file. The next
sync can still skip unchanged chunks using the registry.

## choose chunk boundaries

Use `chunk_strategy` with `sync()` to control where chunks end. Try this for a
directory of Markdown guides that get edited or reorganized frequently.

```python
report = sync(
    source="./docs",
    vector_db=adapter,
    embed_fn=embed,
    embedding_model="text-embedding-3-small",
    chunk_strategy="markdown",
    cache_path=".chunks_embeddings.db",
)
```

| Strategy | Boundary rule | Trade-off |
|---|---|---|
| `fixed` (default) | Break near the size limit, preferring spaces or line breaks. | Edits can shift later chunks. |
| `markdown` | Restart fixed chunking at headings from `#` through `######` outside backtick or tilde fences. | No overlap across sections. Short sections can create small chunks. |
| `content_defined` | Use a rolling hash of up to 32 characters to pick repeatable cuts, preferring whitespace. | Works without headings. Extra scanning and more chunks are possible. |

The strategy applies to all files in a sync. Markdown uses a heading heuristic.
Without recognized headings its output matches fixed chunking. All strategies
use character offsets and the same maximum `chunk_size`. Switching strategies
reconciles the index on the next sync and can trigger a large first update.
Pair either optional strategy with the cache to reuse text that moves to a new
position. See [the comparison](BENCHMARKS.md#chunk-boundaries-and-edit-location).

## benchmarks

On [200 edits to real documents](BENCHMARKS.md#revision-replay), content-defined
chunking with caching used **74.3% fewer embedding inputs** than fixed chunking
with the same cache settings. It also required **60.9% more vector upserts**.
These counts exclude the initial sync. They measure work with a mock embedder.

![Embedding inputs and vector writes across 200 edits](benchmarks/revisions/tradeoff.svg)

[Retrieval quality](BENCHMARKS.md#retrieval-quality-with-minilm) depends on
chunk boundaries. With MiniLM on 10,570 SQuAD questions, fixed and Markdown
chunking reached 84.24% Recall@10, compared with 81.92% for content-defined
chunking. We also checked all 110 GitHub snapshots per strategy with real
embeddings. Every incremental index matched a clean rebuild.

See the [controlled edit comparisons](BENCHMARKS.md#chunk-boundaries-and-edit-location),
[Wikipedia append benchmark](BENCHMARKS.md#wikipedia-append-benchmark) and
[Pinecone validation](PINECONE_VALIDATION.md).

## features

- **Incremental chunk-level re-embedding:** only changed chunks are sent to the embedding API
- **Metadata-only updates:** permission and ACL changes propagate as lightweight PATCH calls, no re-embedding
- **Deletion propagation:** when a source document is deleted, all its chunks are removed from the vector DB automatically
- **Local chunk registry:** SQLite state table mapping every source document to its chunk IDs and content hashes
- **Cost saving report:** every sync reports tokens used, tokens saved, and estimated API cost avoided
- **Vector DB agnostic:** same `sync()` call works across Pinecone, Qdrant, and Weaviate
- **Embedding provider agnostic:** works with OpenAI, Cohere, Voyage, or any self-hosted model

## how it works

<img width="888" height="532" alt="Screenshot 2026-06-07 194153" src="https://github.com/user-attachments/assets/bd45877c-b5ef-42d1-90ab-0dc459f5026f" />

The chunk registry stores one row per chunk:


| field             | description                                           |
| ----------------- | ----------------------------------------------------- |
| `chunk_id`        | stable ID derived from doc path + chunk index         |
| `doc_id`          | which source document this chunk came from            |
| `content_hash`    | xxHash of chunk text: change triggers re-embedding    |
| `metadata_hash`   | xxHash of metadata: change triggers PATCH only        |
| `source_version`  | incremented on each content update                    |
| `active`          | set to false when source document is deleted          |
| `last_synced`     | timestamp of last sync                                |
| `embedding_model` | model used to produce the vector, stored for tracking |


Content and metadata hashes are tracked separately. a permission change on a document propagates to all its chunks as a cheap metadata PATCH, no re-embedding, no GPU or API cost.

## supported vector databases


| Vector DB | Adapter           | Install                               |
| --------- | ----------------- | ------------------------------------- |
| Pinecone  | `PineconeAdapter` | `pip install "chunks-sync[pinecone]"` |
| Qdrant    | `QdrantAdapter`   | `pip install "chunks-sync[qdrant]"`   |
| Weaviate  | `WeaviateAdapter` | `pip install "chunks-sync[weaviate]"` |


Adding a new adapter requires implementing three methods: `upsert`, `patch_metadata`, and `delete`. See `chunks_sync/adapters.py`.

## embedding providers

`embed_fn` is a plain callable — chunks-sync works with any embedding provider.

**OpenAI:**

```python
import openai
client = openai.OpenAI()
 
def embed(texts: list[str]) -> list[list[float]]:
    r = client.embeddings.create(input=texts, model="text-embedding-3-small")
    return [x.embedding for x in r.data]
 
report = sync(source="./docs", vector_db=adapter, embed_fn=embed)
```

**Cohere:**

```python
import cohere
client = cohere.Client("YOUR_KEY")
 
def embed(texts: list[str]) -> list[list[float]]:
    r = client.embed(texts=texts, model="embed-english-v3.0", input_type="search_document")
    return r.embeddings
 
report = sync(
    source="./docs",
    vector_db=adapter,
    embed_fn=embed,
    embedding_model="embed-english-v3.0",
    cost_per_1k_tokens=0.0001,
)
```

**Self-hosted (sentence-transformers / BGE):**

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("BAAI/bge-large-en-v1.5")
 
def embed(texts: list[str]) -> list[list[float]]:
    return model.encode(texts).tolist()
 
report = sync(
    source="./docs",
    vector_db=adapter,
    embed_fn=embed,
    embedding_model="bge-large-en-v1.5",
    cost_per_1k_tokens=0.0,   # self-hosted: no API cost
)
```

The `cost_per_1k_tokens` parameter accepts your model's actual price so the cost report is accurate. Pass `0.0` for self-hosted models.

## permission and metadata sync

When access rights change on a document, pass updated metadata via `metadata_fn`:

```python
from pathlib import Path
 
def get_permissions(path: Path) -> dict:
    return {
        "owner": "hr_team",
        "access": "restricted",
    }
 
report = sync(
    source="./docs",
    vector_db=adapter,
    embed_fn=embed,
    metadata_fn=get_permissions,
)
# chunks-sync detects metadata changed, issues PATCH to vector DB
# zero chunks re-embedded
```

## known limitations

**Chunk identity is position-based.** Chunk IDs are derived from `doc_id + chunk_index`. Inserting content near the beginning of a document shifts downstream chunk indexes, which may cause more chunks to be re-embedded than strictly necessary. Even with a cache hit, moving a chunk to another position can require a vector upsert.

**File renames change IDs.** A warm cache eliminates embedding work for matching text, but the vector database still needs a delete and upsert for each moved chunk.

**SQLite registry is local.** The registry lives at `.chunks_sync.db` next to where you run sync. For distributed or multi-process deployments, a shared registry backend would be needed.

**Switching embedding models.** Set `embedding_model` to a distinct identifier when you change the model or its version. A different identifier triggers a refresh using cached or newly computed vectors for that identifier. Changes to `embed_fn` alone are invisible to the registry. Use an index compatible with the new vector dimensions.

## contributing

```bash
git clone https://github.com/shamikhan005/chunks-sync
cd chunks-sync
uv sync
uv run python test_core.py
```

## License

[MIT](LICENSE)
