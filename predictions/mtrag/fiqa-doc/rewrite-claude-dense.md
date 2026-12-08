# rewrite-claude-dense

Per-run gate file, corpus `mtrag/fiqa-doc`, retriever `dense`, arm `rewrite-claude`. The full prediction is `predictions/mtrag-turns.md`, committed in the same commit, before any run or rewrite call; this file copies the items that bear on this run (pooled numbers are over n = 569; this corpus is one domain of that pool).

## Prediction
Haiku 5.5 Fig. 5 rewrite (cached, sha-pinned), scored as `|user|: ` + reworded version. Δ vs `lastturn` nDCG@10: dense +0.08 (+0.04 to +0.12), bm25 +0.05, rrf +0.06; turns > 1 dense Y = +0.09 (+0.05 to +0.13). vs `rewrite-mixtral` dense +0.01 (−0.02 to +0.04), unsure: a CI excluding 0 flips decider (a). FiQA anchor: doc-level index (BEIR FiQA), qrels collapsed to the parent doc; each Δ has the same sign as on `mtrag/fiqa`.

## Mechanism
See the Mechanism section of `predictions/mtrag-turns.md`: a follow-up turn names nothing the index can match; a rewrite restores the referent; a 256-piece history window is dominated by the previous agent answer and drags retrieval back to passages already shown.
