# rewrite-mixtral-dense

Per-run gate file, corpus `mtrag/fiqa-doc`, retriever `dense`, arm `rewrite-mixtral`. The full prediction is `predictions/mtrag-turns.md`, committed in the same commit, before any run or rewrite call; this file copies the items that bear on this run (pooled numbers are over n = 569; this corpus is one domain of that pool).

## Prediction
Released `*_rewrite.jsonl`, verbatim. Δ vs `lastturn` nDCG@10: dense +0.07 (+0.03 to +0.11), bm25 +0.04 (+0.01 to +0.08), rrf +0.05 (+0.02 to +0.09); on turns > 1 dense Y = +0.08 (+0.04 to +0.12). Kill: dense turns > 1 CI upper bound below 0. H1: bit-identical to `lastturn` on the 74 turn-1 tasks. FiQA anchor: doc-level index (BEIR FiQA), qrels collapsed to the parent doc; each Δ has the same sign as on `mtrag/fiqa`.

## Mechanism
See the Mechanism section of `predictions/mtrag-turns.md`: a follow-up turn names nothing the index can match; a rewrite restores the referent; a 256-piece history window is dominated by the previous agent answer and drags retrieval back to passages already shown.
