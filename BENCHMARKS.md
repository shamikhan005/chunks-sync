# Incremental sync benchmarks

[Read the technical report](docs/tradeoffs.md) for a comparison of embedding
reuse, vector writes and retrieval quality. The sections below give the full
measurements and reproduction steps.

## Retrieval quality with MiniLM

Content-defined chunking required the fewest embedding inputs in the cached
GitHub replay. On the SQuAD development set, it lost **2.31 percentage
points of Recall@10** relative to fixed chunking. It also put an
answer-bearing chunk in the top ten for 145 fewer questions.

### SQuAD 1.1 development set

All 10,570 questions searched across all 48 articles. The benchmark joins the
2,067 supplied paragraphs in source order within each article, separated by
two newlines. It translates the original answer offsets into document offsets.
It adds no titles, headings or answers. Markdown and fixed produced identical
boundaries because these passages lack Markdown headings.

| Strategy | Indexed chunks | Recall@10 | Hit@10 | MRR | Questions with a complete answer span in the index |
|---|---:|---:|---:|---:|---:|
| Fixed | 3,634 | 84.24% | 86.84% | 0.6407 | 10,568 |
| Markdown | 3,634 | 84.24% | 86.84% | 0.6407 | 10,568 |
| Content-defined | 4,764 | 81.92% | 85.47% | 0.6330 | 10,562 |

We resampled 48 source articles with replacement 5,000 times (seed 42), keeping
questions from each article together and comparing strategies on the same
draws. The paired 95% percentile interval for content-defined minus fixed was
−3.08 to −1.61 percentage points for Recall@10. For MRR it was −0.0158 to
+0.0008, so the direction of that difference is less certain. The intervals
describe variation across these articles with one encoder and a fixed search
index. These retrieval scores cannot be compared with official SQuAD answer
exact match or F1.

### GitHub documentation after revision replay

We replayed all 110 snapshots of the ten GitHub files in the
[revision manifest](benchmarks/revisions/sources.csv), including the 100
updates. After the final versions were indexed, we searched across all ten
files. The [30 custom questions](benchmarks/retrieval/github_queries.csv)
were written from those versions before ranking, with three questions per file.
Each label identifies one passage by source, commit and half-open character
offsets after line-ending normalization. Other valid passages may be unlabeled.
This is a small diagnostic for the actual revision corpus.

| Strategy | Edit inputs | Vector upserts | Final chunks | Recall@10 | Hit@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 3,528 | 6,076 | 1,413 | 85.00% | 86.67% | 0.5935 |
| Markdown | 1,077 | 5,501 | 1,606 | 90.00% | 90.00% | 0.6953 |
| Content-defined | 746 | 7,030 | 1,870 | 81.67% | 83.33% | 0.5833 |

Markdown retrieved a labeled passage in the top ten for 27 of 30 questions,
compared with 26 for fixed and 25 for content-defined. Markdown also required
the fewest vector upserts. Content-defined reduced embedding inputs by 78.9%
relative to fixed but increased upserts by 15.7%. The small differences in
hit counts warrant testing on a larger set of documentation questions.

All 30 labeled spans were present in each final index. The encoder truncated
10 fixed, 11 Markdown and 2 content-defined chunks in the final document set.
The edit counts exclude the initial sync and include cache reuse.

### Scoring and validation

- We used the [all-MiniLM-L6-v2 encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
  locally with float32 ONNX inference, attention-masked mean pooling and L2
  normalization. Search ranks every chunk by cosine similarity. Ties follow
  document order and then chunk index. All strategies use a maximum of 512
  characters and a requested overlap of 64.
- A chunk is relevant if the portion seen by the model contains a complete
  labeled span in the right document. Multiple annotations are accepted.
  Partial answers and identical strings elsewhere receive no credit. The
  tokenizer caps inputs at 256 tokens. It truncated no SQuAD chunks.
- **Recall@10** averages the fraction of each question's relevant chunks in
  the first ten results. **Hit@10** counts the fraction of questions with
  at least one such result. **MRR** averages the reciprocal rank of the first
  relevant chunk over the full ranking. Each question carries equal weight,
  and questions without a complete indexed answer score zero. Overlap can
  produce multiple relevant chunks, so Hit@10 helps interpret Recall@10.
- After every snapshot we checked IDs, vectors and metadata against a fresh
  index with the same strategy and no sync cache. All 330 GitHub checks
  matched. Identical final vectors and IDs imply identical exact rankings
  under the same tie rule. A separate local feature store memoizes the
  model output for each unique string for both paths. Each live index gets
  its own initially empty sync cache and sees only its current and previous
  snapshots. Update inputs count texts requested by sync. We did not measure
  physical model calls, billing, latency or generation quality.

### Run the retrieval evaluation

Run from the repository root with Python 3.13 and uv. The first run downloads
the pinned encoder, tokenizer, [SQuAD development data](https://rajpurkar.github.io/SQuAD-explorer/)
and missing GitHub snapshots. The script verifies SHA-256 digests before use.
It requires no API key and keeps the model, vectors and source documents in
the ignored `benchmarks/data/` directory.

```sh
uv run --no-project --python 3.13 --with-requirements benchmarks/requirements-retrieval.txt python benchmarks/benchmark_retrieval.py --download
```

Omit `--download` to require local assets. Delete only
`benchmarks/data/retrieval/features.db` with the benchmark stopped to force
fresh inference. Compare `benchmarks/results/retrieval/metrics.json` with the
[recorded metrics](benchmarks/retrieval/metrics.json). GitHub first-relevant
ranks follow the query CSV row order. Minor numeric differences across CPUs
can change near-tied ranks. The script also checks that GitHub update inputs
and upserts match the recorded revision replay.

## Revision replay

**Which strategy minimizes embedding work as documents change?** We replayed
200 updates across 20 public documents. Content-defined chunking used the
fewest embedding inputs when the cache was enabled and the most when it was
disabled. Markdown used the fewest vector upserts overall.

![Totals for all three strategies with caching enabled](benchmarks/revisions/tradeoff.svg)

### Results across both sources

The first version of each document populated the index. The remaining ten
versions contributed to the edit totals. All six configurations saw the
same history in the same order.

| Strategy | Initial index chunks | Edit inputs, cache off | Edit inputs, cache on | Edit characters embedded, cache on | Edit upserts, either mode |
|---|---:|---:|---:|---:|---:|
| Fixed | 3,792 | 11,494 | 5,567 | 2,786,088 | 11,494 |
| Markdown | 4,000 | 11,422 | 3,157 | 1,545,696 | 11,422 |
| Content-defined | 4,968 | 18,492 | 1,432 | 572,833 | 18,492 |

Compared with cached fixed chunking, cached content-defined chunking reduced
embedding inputs by **74.3%** and embedded characters by **79.4%**. The number
of batched embedder calls barely changed (187 to 186). Vector upserts rose
**60.9%**, and the initial index held **31.0%** more chunks. Including the
initial embedding work narrows the input reduction to **32.0%** (9,358 to 6,363).

The cache can reuse the vector for unchanged text even when the text moves.
IDs still depend on the document and position. A shifted chunk can therefore
avoid embedding and still need an upsert. This distinction matters for a
remote database that charges per write.

### How consistent was the result?

| Source, 100 updates each | Cached fixed inputs | Cached Markdown inputs | Cached content-defined inputs |
|---|---:|---:|---:|
| English Wikipedia | 2,039 | 2,080 | 686 |
| GitHub documentation | 3,528 | 1,077 | 746 |

With caching enabled, content-defined chunking used fewer inputs than fixed
across all 20 document histories when summed per document. On individual
updates it used fewer inputs 138 times, tied 34 times and used more 28 times.
The median fell from 7 to 2. Eleven updates restored a previously seen
snapshot, and all three cached strategies used zero new inputs on those updates.

Document sizes vary widely. For example, the Node.js file system reference
alone accounts for 1,854 of the 3,528 cached fixed inputs on GitHub.
On the Wikipedia article about artificial intelligence, switching from
cached fixed to cached content-defined chunking reduced inputs from 500 to
57 but increased upserts from 2,110 to 6,087.

### Corpus and checks

- The [manifest](benchmarks/revisions/sources.csv) pins 220 snapshots by revision
  ID or commit SHA, UTC timestamp and SHA-256 of the UTF-8 source. The sample
  is a convenience selection of technical material. For each document we used
  the 11 latest versions returned before the end of 2026 UTC, ordered oldest first.
- The 10 English Wikipedia histories use consecutive revisions from the
  [MediaWiki revisions API](https://www.mediawiki.org/wiki/API:Revisions).
  We used raw wikitext, including markup and references. Markdown mode does
  not recognize MediaWiki headings and may interpret numbered list markers as
  headings. The Markdown comparison on this source is a control.
- The other 10 histories use [path-specific GitHub commits](https://docs.github.com/en/rest/commits/commits#list-commits)
  on each repository's default branch. Nine files are Markdown and one is
  reStructuredText. GitHub snapshots span different time periods across projects.
- Each document, strategy and cache setting has independent state. Only earlier
  versions of that document can warm its cache. We use a 512-character maximum,
  64-character requested overlap, and the same local path throughout each history.
- All **1,320** incremental states (120 initial and 1,200 subsequent) matched
  fresh uncached indexes for the same strategy. The comparison checks IDs,
  deterministic text fingerprints and metadata. The offline adapter cannot
  measure production latency, billing, semantic retrieval quality or answer accuracy.

### Reproduce the replay

From the repository root, run the first command once to download, verify
and benchmark the pinned content. Subsequent runs can work offline with the
same Python environment.

```sh
uv run python benchmarks/benchmark_revisions.py --download
uv run python benchmarks/benchmark_revisions.py
```

The script keeps source bytes under the ignored `benchmarks/data/revisions/`
directory. Missing or altered snapshots fail the run. The source text stays
out of the repository. For Wikipedia attribution, open
`https://en.wikipedia.org/wiki/Special:PermanentLink/<revision>` and its
page history. GitHub sources live at `https://github.com/<owner>/<repo>/blob/<revision>/<path>`.
The source projects retain their own licenses.

The script writes `events.csv` (one row per state), `documents.csv`, `summary.csv`
and `tradeoff.svg` under `benchmarks/results/revisions/`. Compare your output
with the committed [per-document counts](benchmarks/revisions/documents.csv)
and [source totals](benchmarks/revisions/summary.csv). The `initial_*` columns
describe the first sync. Other totals exclude it. `rebuild_*` counts the
reference work for those same edits. `calls` counts batches passed to the mock
embedder, and `inputs` counts the individual texts in those batches.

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
