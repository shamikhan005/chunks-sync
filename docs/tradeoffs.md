# When does reusing embeddings save work?

Move a section from the top of a guide to the bottom and its embedding is
still valid. The vector index still needs an update because the section
has changed position.

We tested how often that distinction matters by replaying edits to public
documents. We then measured how chunk boundaries affected retrieval using
a separate question set. **Keep fixed chunking as a baseline. For frequently
edited Markdown, try heading boundaries first.** Content-defined boundaries
are worth testing when embedding volume dominates the cost of updates.

## One edit, two kinds of work

The registry identifies a chunk by document path and position. The optional
cache identifies a vector by exact chunk text and model configuration.
Swapping two distinct, single-chunk sections changes both positions. With a warm
cache, that edit takes two vector upserts and zero new embedding inputs.
The [local demo](../examples/local_demo.py) runs this example.

We replayed ten updates per document for ten Wikipedia articles and ten GitHub files.
Each history started with its own empty registry and cache. Each strategy
used a 512-character maximum and 64 characters of requested overlap. The
first sync populated the index and is excluded from the chart.

![Of 18,492 content-defined upserts, 17,060 reused vectors. Fixed reused 5,927 of 11,494 and Markdown reused 8,265 of 11,422.](upserts.svg)

Content-defined chunking found repeatable boundaries after edits. Compared
with cached fixed chunking, it sent **74.3% fewer texts** to the embedder
and wrote **60.9% more vectors**. Without caching, every upsert needed an
embedding, so content-defined chunking sent the most texts of the three.

Three details change how to interpret those percentages.

- **Initial load.** Including the first sync narrows the input reduction to
  32.0%. Content-defined chunking started with 4,968 chunks versus 3,792 for fixed.
- **Batching.** The number of calls to the embedding function barely moved,
  from 187 to 186. The batches got smaller. Embedded characters fell by 79.4%.
- **Variation across edits.** Content-defined chunking used fewer inputs than
  fixed across each of the 20 histories, but on 28 of 200 individual edits
  it used more. The sample includes 11 reversions to earlier snapshots.

These are counts from an offline replay. Actual cost depends on tokenization,
write pricing, batching and storage. We did not measure serving latency.

## File format changes the result

Nine GitHub files were Markdown. Across **90 updates**, Markdown and
content-defined chunking sent similar numbers of texts to the embedder. This breakdown uses only the
`.md` rows with caching enabled in the [per-file results](../benchmarks/revisions/documents.csv).

| Strategy | Embedding inputs | Characters embedded | Vector upserts |
|---|---:|---:|---:|
| Fixed | 3,033 | 1,522,552 | 5,022 |
| Markdown | 582 | 262,751 | 4,447 |
| Content-defined | 547 | 218,142 | 5,887 |

Markdown chunking restarts at each heading, which can contain the effects
of an edit within a section. It needed 35 more inputs than content-defined
chunking and avoided 1,440 upserts. The tenth file, a reStructuredText guide,
accounted for 296 of the 331 extra inputs in the full GitHub comparison.
This is an exploratory breakdown of nine files. One large Node.js reference
alone contributed 1,854 of the 3,033 fixed inputs.

## Do the same passages still rank highly?

We searched the final versions of **all ten GitHub files** with MiniLM.
Markdown put a labeled passage in the top ten for 27 of 30 custom questions,
fixed for 26 and content-defined for 25. A gap of one or two questions is
too small to guide a general recommendation.

For a larger test, we searched 48 SQuAD articles for each of 10,570 questions.
We ranked all chunks by cosine similarity. A relevant chunk had to contain
a complete labeled answer span visible to the encoder in the correct article.
Fixed and Markdown produced identical chunks because there were no recognized
headings. This comparison therefore tests two distinct boundary patterns.

![Content-defined minus fixed. Recall@10 fell by 0.0231 and Hit@10 by 0.0137. The interval for the MRR difference includes zero.](retrieval.svg)

**Recall@10** measures the fraction of relevant chunks retrieved per question.
It fell from 84.24% to 81.92%, a 2.31 percentage point drop using unrounded
scores. The paired 95% interval for the drop was 1.61 to 3.08 points,
resampling whole articles. Because overlap can give a question multiple
relevant chunks, we also measured **Hit@10**, the share of questions with
at least one relevant result. Content-defined chunking returned a hit for
145 fewer questions. The difference in mean reciprocal rank (MRR) was less
certain.

The 74.3% input reduction and 2.31 percentage point recall drop come from
different corpora. A new collection may show a different trade-off. We tested
retrieval with one encoder and did not evaluate generated answers.

## What to check on your own data

1. Replay representative edits with and without caching. Include the first
   sync if you rebuild frequently. Count upserts separately from inputs.
2. Compare the incremental index against a fresh build **with the same
   strategy**. All 330 GitHub snapshot checks with MiniLM matched on IDs,
   vectors and metadata. This isolates chunking differences from stale data.
3. Check retrieval on your own questions before changing boundaries. Inspect
   misses where an answer straddles a boundary or falls beyond the encoder limit.

## Reproduce the figures

From the repository root, run `python benchmarks/report_charts.py` with Python
3.13. It reads the committed [replay counts](../benchmarks/revisions/summary.csv)
and [retrieval metrics](../benchmarks/retrieval/metrics.json) using only the
standard library. To rerun the experiments, follow the
[revision replay](../BENCHMARKS.md#reproduce-the-replay) and
[retrieval evaluation](../BENCHMARKS.md#run-the-retrieval-evaluation) instructions.

[Back to the project](../README.md)
