# Chunking Strategy Benchmark — Week 3

## Setup
- Corpus: 35-document subset of `vectara/open_ragbench` (arxiv split), same subset used in Week 3 RAG API project
- Embedding model: `all-MiniLM-L6-v2` (384-dim), consistent across all strategies for fair comparison
- Vector store: PostgreSQL + pgvector (cosine distance)
- Evaluation set: 312 queries from `qrels.json` whose gold document falls within the 35-doc subset

## Strategies Compared

| Strategy | Method | Avg Chunks/Doc | Chunk Size |
|---|---|---|---|
| Fixed-size | `RecursiveCharacterTextSplitter`, no overlap | ~211 | 500 chars |
| Fixed-size + overlap | Same splitter, 100-char overlap | ~218 | 500 chars, 100 overlap |
| Semantic | `SemanticChunker` (embedding-based breakpoints) | ~34 | Variable |

## Hit Rate Results (Top-K retrieval)

| Strategy | Top-K | Hit Rate | Hits/Total |
|---|---|---|---|
| fixed | 3 | 1.000 | 312/312 |
| fixed | 5 | 1.000 | 312/312 |
| fixed_overlap | 3 | 1.000 | 312/312 |
| fixed_overlap | 5 | 1.000 | 312/312 |
| semantic | 3 | 0.923 | 288/312 |
| semantic | 5 | 0.939 | 293/312 |

## Analysis

Fixed-size chunking (with and without overlap) achieved a perfect hit rate on this corpus. This is partly a property of the test set rather than the strategy alone — with only 35 topically distinct documents, retrieval is an easier problem than it would be at production scale with thousands of overlapping-topic documents. A more discriminating benchmark would need a larger, more topically dense corpus.

Semantic chunking underperformed slightly (92–94%). It produces far fewer, larger chunks per document (~34 vs ~211-218), which means each chunk covers more ground topically — but with fewer total chunks in the index, there's a higher chance a specific fact needed for a query ends up outside the top-k results. The overlap variant of fixed-size chunking showed a marginal improvement over plain fixed-size in raw chunk count but no measurable hit-rate difference at this corpus scale — its benefit (reducing context loss at chunk boundaries) likely matters more for generation quality than for whether the *right* chunk is retrieved at all.

## Trade-offs Summary

- **Fixed-size**: simple, fast, predictable — but can cut sentences/ideas mid-chunk at boundaries, which hurts context, not necessarily recall.
- **Fixed-size + overlap**: mitigates boundary-cutting at the cost of redundant storage and slightly more chunks to embed/search.
- **Semantic**: chunk boundaries respect meaning, better for coherent context — but fewer chunks per doc means less "surface area" in the index, which can lower recall at low k for narrowly-worded queries.

## Connection to "Lost in the Middle" (Liu et al., 2023)

Retrieval hit rate only tells us whether the right chunk *reaches* the top-k — it says nothing about whether the LLM actually uses it once it's in the context window. Liu et al. show that models are much better at using information placed at the start or end of a long context than information buried in the middle. This means chunking and retrieval decisions aren't the whole story: even a strategy with perfect hit rate (like fixed-size here) could still produce poor answers if the correctly-retrieved chunk gets placed in the middle of a large context window during generation. The next step beyond this benchmark would be to also test how chunk *ordering* in the final prompt affects answer quality, not just whether the chunk was retrieved.