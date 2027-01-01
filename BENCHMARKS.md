# Incremental sync benchmarks

## Chunk boundaries and edit location

On the [frozen guide](benchmarks/fixtures/guide.md), Markdown chunking with
a warm cache used the fewest embedding inputs across 11 edits. Content-defined
chunking had the lowest mean when the only change was where we inserted text.

| Strategy | Initial chunks | Inputs without cache | Inputs with cache | Characters embedded with cache | Vector upserts with cache |
|---|---:|---:|---:|---:|---:|
| Fixed | 17 | 93 | 59 | 28,604 | 93 |
| Markdown | 21 | 70 | 4 | 761 | 70 |
| Content-defined | 22 | 83 | 11 | 4,339 | 83 |

The totals exclude the initial sync. For example, reordering two sections
with Markdown chunking and a warm cache required zero new embeddings. The
sections kept their original text, but their positions changed and the index
still needed writes. Without caching, inserting a paragraph before the first
heading required 22 embedding inputs for Markdown versus 17 for fixed.

### Moving the insertion point

![Embedding inputs at 21 insertion positions](benchmarks/chunking/insertions.svg)

In a separate test we inserted the same 65 characters at 5% intervals from
the first to the last character boundary, rounding offsets down. Each of the
21 trials per strategy started with its own warm cache. The mean number of
embedding inputs was 9.48 for fixed, 2.19 for Markdown and 1.76 for
content-defined chunking. These offsets can fall inside words or markup.
The 50% offset differs from the middle edit above, which uses the next blank line.

The experiment uses one Markdown document, mock embeddings, a maximum of 512
characters and 64 characters of requested overlap. Markdown resets overlap at
each heading. Content-defined chunking searches the last half of the available
stride for a cut, favoring whitespace, then the lowest rolling hash of the
preceding 32 characters, then the rightmost tie. This can realign boundaries
after an insertion. The extra initial chunks and scanning cost matter when
choosing a strategy. Retrieval quality and end-to-end latency remain unmeasured.

### Reproduce the comparison

```sh
uv run python benchmarks/compare_chunkers.py
uv run python benchmarks/benchmark_edits.py --strategy markdown --cache --check
```

The first command writes JSON and SVG to `benchmarks/results/chunking/`.
It repeats each named edit five times in each of six configurations and runs
the insertion test once per offset with caching. Each incremental index must
match a separate uncached rebuild **using the same strategy**. See the
[recorded counts and offsets](benchmarks/chunking/comparison.json).
The second command gives per-edit timings and counts for one configuration.

## Embedding cache results with fixed chunking

The benchmark uses a [frozen copy of the README](benchmarks/fixtures/guide.md)
from commit `9c6e03f`. Each case starts with a new registry and one initial
sync. The cached run also starts with an empty cache, which the initial sync
populates. Only the subsequent edit contributes to the counts below.

| Edit | Inputs without cache | Inputs with cache | Cache hits |
|---|---:|---:|---:|
| Rename | 17 | 0 | 17 |
| Duplicate | 17 | 0 | 17 |
| Reorder sections | 16 | 16 | 0 |
| Insert at top | 17 | 17 | 0 |
| Insert in middle | 9 | 9 | 0 |
| Append | 1 | 1 | 0 |
| Delete paragraph | 16 | 16 | 0 |
| No change, metadata only, delete or empty | 0 | 0 | 0 |
| **Total across 11 independent edits** | **93** | **59** | **34** |

The cache avoided 34 of 93 embedding inputs (36.6%) in this mix. Both runs
made 93 vector upserts and matched the uncached clean rebuild in all 11 cases.
All savings came from renaming and duplicating the file. Moving sections shifted
chunk boundaries in this sample, so none of the 16 changed inputs matched.
The [cached JSON](benchmarks/cached/edits.json) includes counts per scenario.

![Cached inputs compared with uncached rebuilds](benchmarks/cached/edits.svg)

## Original baseline without caching

The same 65 characters added at the top, middle and end of the README caused
17, 9 and 1 embedding inputs respectively. Each edit made one batched call to
`embed_fn`. A rename or duplicate required all 17 inputs. A metadata change
required 17 patches and zero embeddings.

![Embedding inputs by edit before correctness fixes](benchmarks/baseline/edits.svg)

The [baseline JSON](benchmarks/baseline/edits.json) records the original engine
at `ca16290` with the frozen README. Emptying the file left 17 stale
vectors even though the work counter was zero. After the fix, all 11 cases
matched a clean rebuild, including removal of all 17 vectors in that case.

Run the comparison from the repository root with Python 3.13 and the project
dependencies installed.

```sh
uv run python benchmarks/benchmark_edits.py --check --repeats 5
uv run python benchmarks/benchmark_edits.py --check --cache --repeats 5 --out benchmarks/results/cached
uv run --extra dev python -m pytest -q
```

Each trial starts from an isolated index of the same README, applies one edit,
then rebuilds from the edited files using a second registry at the same source
path. The check compares IDs, deterministic mock vectors and metadata. The
`--check` flag exits with code 1 on any mismatch. Fresh JSON and SVG files go
to `benchmarks/results/edits/` by default. Compare the document digest before comparing runs.

The timer covers only the incremental sync, including SQLite and the in-memory
adapter. The JSON reports median milliseconds, estimated tokens (roughly four
characters per token), actual input characters, function calls, vector operations
and index differences. These small offline trials cannot establish retrieval
quality, production latency or provider billing.

## Wikipedia append benchmark

Benchmarked against 99 Wikipedia articles (3.59M characters, ~36K chars/doc average).
Corpus represents a realistic internal knowledge base, varied topics, substantial length.

Dataset: public Wikipedia articles via `wikipedia-api`.
Benchmark script: [`benchmarks/run_benchmark.py`](benchmarks/run_benchmark.py)
Reproducible: `uv run python benchmarks/run_benchmark.py --data benchmarks/data/wiki_100`

Embedding model:
- OpenAI-compatible benchmark assumptions
- Approximate token count: 1,015,891
- Cost model: text-embedding-3-small pricing ($0.00002 / 1K tokens)

### Cold Start

First sync into an empty vector index.

| Metric | Value |
|----------|----------|
| Chunks embedded | 8,130 |
| Tokens embedded | 1,015,891 |
| Vector upserts | 8,130 |
| Time | 1.25s |

All chunks are embedded and written to the vector database.

### No Changes

Second sync with no document modifications.

| Metric | Value |
|----------|----------|
| Chunks embedded | 0 |
| Chunks skipped | 8,130 |
| Vector upserts | 0 |
| Embedding savings | 100% |
| Time | 0.09s |

No embeddings are generated because chunk content hashes match the registry.

### Edit 1% of Documents

1 of 99 documents modified.

| Metric | Value |
|----------|----------|
| Chunks re-embedded | 1 |
| Chunks skipped | 8,129 |
| Vector upserts | 1 |
| Embedding savings | 99.99% |
| Time | 0.09s |

The benchmark appends a short paragraph to one document. Because chunk IDs are position-based, existing chunks stay at the same positions and are skipped. Only the affected chunk is embedded.

### Edit 5% of Documents

4 of 99 documents modified.

| Metric | Value |
|----------|----------|
| Chunks re-embedded | 4 |
| Chunks skipped | 8,126 |
| Vector upserts | 4 |
| Embedding savings | 99.95% |
| Time | 0.13s |

Only affected chunks are re-embedded.

### Edit 10% of Documents

9 of 99 documents modified.

| Metric | Value |
|----------|----------|
| Chunks re-embedded | 10 |
| Chunks skipped | 8,121 |
| Vector upserts | 10 |
| Embedding savings | 99.88% |
| Time | 0.19s |

Even with 10% of documents modified, fewer than 0.2% of chunks required re-embedding.

### Delete 5% of Documents

4 documents removed from the corpus.

| Metric | Value |
|----------|----------|
| Chunks deleted | 260 |
| Embedding calls | 0 |
| Time | 0.09s |

Orphaned vectors are automatically removed from the index. No manual cleanup required.

### Metadata-Only Update

ACL / permission metadata changed.

| Metric | Value |
|----------|----------|
| Chunks re-embedded | 0 |
| Metadata PATCH operations | 208 |
| Embedding calls | 0 |

Permission changes propagate as lightweight PATCH calls to the vector DB. No re-embedding. No GPU or API cost.

<img width="957" height="632" alt="Screenshot 2026-06-12 222826" src="https://github.com/user-attachments/assets/3da871a2-8082-4229-a931-cc2f1e3ab19d" />

<img width="1037" height="517" alt="Screenshot 2026-06-12 222833" src="https://github.com/user-attachments/assets/83de2bde-ccf6-42a0-a614-741ea90075b3" />

<img width="982" height="636" alt="Screenshot 2026-06-12 222905" src="https://github.com/user-attachments/assets/131e4ee1-8dd4-458f-a3fd-3f543e14e824" />

<img width="952" height="508" alt="Screenshot 2026-06-12 222918" src="https://github.com/user-attachments/assets/341fdb03-6d6f-403c-845a-64a2e2aa4a20" />

<img width="927" height="630" alt="Screenshot 2026-06-12 223048" src="https://github.com/user-attachments/assets/f6840eb0-86de-4433-9a38-6955339058dc" />

<img width="1008" height="511" alt="Screenshot 2026-06-12 223101" src="https://github.com/user-attachments/assets/856e76a2-a5df-4b94-8549-e12a0b1d82fb" />

### note on timing

The Wikipedia benchmark uses mock embeddings and an in-memory adapter.
The historical JSON field `api_calls_made` counts vector upserts. The embedding
function can process multiple inputs in a batch. The published timings describe
these runs on 99 documents, and include scanning and chunking unchanged files.
