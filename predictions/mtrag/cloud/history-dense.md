# history-dense

Per-run gate file, corpus `mtrag/cloud`, retriever `dense`, arm `history`. The full prediction is `predictions/mtrag-turns.md`, committed in the same commit, before any run or rewrite call; this file copies the items that bear on this run (pooled numbers are over n = 569; this corpus is one domain of that pool).

## Prediction
Left-truncated to the last 254 MiniLM word pieces (cut at a word start), same string for every retriever. Δ vs `lastturn` nDCG@10: dense −0.04 (−0.09 to −0.005), CI below 0; bm25 −0.03 (−0.08 to +0.02); rrf −0.03. H1: bit-identical to `lastturn` on the 74 turn-1 tasks.

## Mechanism
See the Mechanism section of `predictions/mtrag-turns.md`: a follow-up turn names nothing the index can match; a rewrite restores the referent; a 256-piece history window is dominated by the previous agent answer and drags retrieval back to passages already shown.
