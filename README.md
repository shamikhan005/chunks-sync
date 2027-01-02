# chunks-sync

Keep a vector index in sync with a directory of documents. Run `sync()` after
an edit to embed changed chunks, patch metadata and remove deleted content.
An optional SQLite cache lets moved or repeated text reuse its embedding.

[Try it locally](#try-it-locally) · [Connect an index](#connect-an-index) · [Technical report](docs/tradeoffs.md) · [Benchmarks](BENCHMARKS.md)

## Try it locally

With Python 3.13+ and uv, run the commands below. The demo uses a
temporary directory, an in-memory index and two word counts as stand-in
vectors. It needs no API key or database server.

```sh
git clone https://github.com/shamikhan005/chunks-sync.git
cd chunks-sync
uv run --no-project --python 3.13 --with xxhash==3.7.0 python -m examples.local_demo
```

```text
Step           Inputs   Hits  Upserts  Patches  Deletes
First sync          2      0        2        0        0
No change           0      0        0        0        0
Swap sections       0      2        2        0        0
Edit setup          1      0        1        0        0
New audience        0      0        0        2        0
Delete file         0      0        0        0        2
```

**Why does swapping sections cause two writes?** The registry tracks each
chunk by file path and position. Both positions changed, but the cache
recognized both texts. [See the six steps in code](examples/local_demo.py).

## Connect an index

Install from Git in your application environment. This example uses OpenAI
embeddings and an existing Pinecone index with compatible dimensions.

```sh
python -m pip install git+https://github.com/shamikhan005/chunks-sync.git openai
```

Set `PINECONE_API_KEY`, `PINECONE_INDEX` and `OPENAI_API_KEY` in the environment.
Create a `docs/` directory containing your source files. Each run updates the
specified namespace and can incur provider charges.

```python
import os

from openai import OpenAI
from pinecone import Pinecone

from chunks_sync import PineconeAdapter, sync

client = OpenAI()
model = "text-embedding-3-small"
index = Pinecone(api_key=os.environ["PINECONE_API_KEY"]).Index(os.environ["PINECONE_INDEX"])


def embed(texts):
    response = client.embeddings.create(input=texts, model=model)
    return [item.embedding for item in response.data]


report = sync(
    source="./docs",
    vector_db=PineconeAdapter(index, namespace="guides"),
    embed_fn=embed,
    embedding_model=model,
    registry_path=".chunks_sync.db",
    cache_path=".chunks_embeddings.db",
    chunk_strategy="markdown",
)
print(report.embedding_inputs, report.cache_hits)
```

Run the same code again after an edit. **Use one registry per source directory
and destination namespace.** Files missing from a scan are treated as deleted.
Keep the same path convention between runs.

Supported inputs are `.txt`, `.md`, `.rst` and PDFs with `pypdf` installed.
See [integration notes](docs/integrations.md) for adapters, alternative
embedders, metadata and cache management.

## Choose chunk boundaries

| `chunk_strategy` | How it splits | When to try it |
|---|---|---|
| `fixed` (default) | Break near the size limit, preferring whitespace. | Start here for plain text or a baseline. |
| `markdown` | Restart at headings outside fenced code blocks. | Sections change independently or move around. |
| `content_defined` | Pick boundaries using a rolling hash of nearby text. | Edits shift long passages and you can cache embeddings. |

Defaults are `chunk_size=512` and `overlap=64`, in characters. Markdown mode
recognizes headings from `#` through `######`, with no overlap across sections.
Without recognized headings it behaves like fixed chunking. Switching strategies
can trigger a large update on the next sync.

## What the benchmarks show

Across 200 edits to 20 public documents, cached content-defined chunking sent
**74.3% fewer texts** to the embedder than cached fixed chunking but required
**60.9% more vector upserts**. The comparison excludes initial indexing.
Markdown used the fewest upserts. Actual costs depend on your providers.

![Embedding inputs plus cache hits equal vector upserts. Fixed used 5,567 inputs, Markdown 3,157 and content-defined 1,432.](docs/upserts.svg)

In a separate retrieval test with MiniLM on 10,570 SQuAD questions, fixed
and Markdown reached 84.24% Recall@10. Content-defined reached 81.92%.
For each strategy, we also compared incremental indexes with fresh builds
after every GitHub snapshot. All 330 checks matched.

[Read the technical report](docs/tradeoffs.md) · [Reproduce the experiments](BENCHMARKS.md) · [Pinecone validation](PINECONE_VALIDATION.md)

## How sync works

Every run scans the source files and compares their chunks with a local
SQLite registry. Content and metadata have separate hashes.

| Change | Embedding work | Index operation |
|---|---|---|
| Same position, content, model and metadata | None | Skip |
| Metadata only | None | Patch existing metadata |
| New position, changed text or new model ID | Embed on cache miss | Upsert vector and metadata |
| Removed file or obsolete chunk | None | Delete old ID |

Caching is off by default. Enable it with `cache_path` for deterministic
embeddings. Cache entries survive source deletion. Changing `embed_fn` alone
does not invalidate existing vectors. See [state and retention](docs/integrations.md#state-and-retention)
before switching models or sharing a cache.

## Development

```sh
uv sync --extra dev
uv run --extra dev python -m pytest -q
uv run python benchmarks/report_charts.py
```

[MIT license](LICENSE)
