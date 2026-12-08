# lastturn-dense

Per-run gate file, corpus `mtrag/fiqa-doc`, retriever `dense`, arm `lastturn`. The full prediction is `predictions/mtrag-turns.md`, committed in the same commit, before any run or rewrite call; this file copies the items that bear on this run (pooled numbers are over n = 569; this corpus is one domain of that pool).

## Prediction
Baseline arm: the released `*_lastturn.jsonl` text, verbatim. Levels: dense nDCG@10 0.25 (0.17–0.33), bm25 0.14 (0.08–0.21), rrf − dense −0.02 (−0.07 to +0.03). Turn 1 minus turns > 1 (dense, two-sample bootstrap) X = +0.18 (+0.08 to +0.30). FiQA anchor: doc-level index (BEIR FiQA), qrels collapsed to the parent doc; each Δ has the same sign as on `mtrag/fiqa`.

## Mechanism
See the Mechanism section of `predictions/mtrag-turns.md`: a follow-up turn names nothing the index can match; a rewrite restores the referent; a 256-piece history window is dominated by the previous agent answer and drags retrieval back to passages already shown.
