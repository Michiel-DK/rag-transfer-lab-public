# questions-dense

Per-run gate file, corpus `mtrag/fiqa-doc`, retriever `dense`, arm `questions`. The full prediction is `predictions/mtrag-turns.md`, committed in the same commit, before any run or rewrite call; this file copies the items that bear on this run (pooled numbers are over n = 569; this corpus is one domain of that pool).

## Prediction
Δ vs `lastturn` nDCG@10: unsure; dense +0.01 (−0.04 to +0.05), bm25 +0.03 (−0.01 to +0.07). H1: bit-identical to `lastturn` on the 74 turn-1 tasks. FiQA anchor: doc-level index (BEIR FiQA), qrels collapsed to the parent doc; each Δ has the same sign as on `mtrag/fiqa`.

## Mechanism
See the Mechanism section of `predictions/mtrag-turns.md`: a follow-up turn names nothing the index can match; a rewrite restores the referent; a 256-piece history window is dominated by the previous agent answer and drags retrieval back to passages already shown.
