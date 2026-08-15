# Week 4 Reflection — Observability with Langfuse

## Setup
Added Langfuse tracing to the `/ask` endpoint (LangChain LCEL RAG chain) using
`langfuse.langchain.CallbackHandler`, passed via `config={"callbacks": [handler]}`
on every `chain.invoke()` call. Also added Redis caching in front of the pipeline,
keyed on the normalized question text, with a 1-hour TTL.

## What the traces showed

Ran 10 different queries against the pipeline and reviewed each trace in Langfuse.

| Query | Retrieval (`get_context`) | Generation (LLM) | Total |
|---|---|---|---|
| "What datasets are used..." (first query, cold start) | 45.68s | 5.66s | 51.34s |
| "What are the main findings..." | 0.04s | 34.33s | 34.38s |
| "What models are compared..." | ~0.05s | ~13.8s | 13.88s |
| "What psychological themes..." | 0.03s | 2.54s | 2.57s |

Tokens for a typical query: ~387 prompt tokens → ~287 completion tokens (≈674 total).

**Slowest step overall:** retrieval (`get_context`) was the single biggest number in
the very first request (45.68s), but that was a one-time cold start — the
`all-MiniLM-L6-v2` embedding model was being loaded into memory for the first time.
For every query after that, retrieval consistently took 0.03–0.05s.

**Most token-expensive / consistently slowest step:** once past the cold start, the
**LLM generation step** (Gemini call) was the real bottleneck, and its latency scaled
with how broad the question was — vague, wide-scope questions ("what are the main
findings") triggered long, multi-part answers (34s+), while narrow, specific
questions ("what psychological themes are discussed") finished in ~2.5s.

## What I'd change based on this

1. **Warm up the embedding model at container startup** (load it once when the app
   boots, not on the first request) so the first real user doesn't eat the 45s
   cold-start cost.
2. **Encourage/constrain question specificity** — since generation time tracks
   question breadth, tightening the prompt template to ask for more concise answers
   (or capping `max_tokens`) would cut latency on broad questions without hurting
   answer quality much.
3. **Redis caching already solves the repeat-query problem well** — a second call to
   the same question dropped from 51.34s to ~20ms, so for a QA system with any
   repeat traffic, caching is already the single biggest latency win available.
4. Next iteration: use Langfuse's evaluation scores (or RAGAS) to check whether the
   retrieved chunks are actually relevant, not just fast — retrieval being fast
   doesn't mean it's retrieving the *right* chunks.