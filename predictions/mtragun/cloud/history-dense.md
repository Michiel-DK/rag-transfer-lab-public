# history-dense

Per-run gate file, corpus `mtragun/cloud`, retriever `dense`, arm `history`. The full prediction is `predictions/mtrag-turns.md`, committed in the same commit, before any run or rewrite call; this file copies the items that bear on this run (pooled numbers are over n = 569; this corpus is one domain of that pool).

## Prediction
Held-out: Δ vs `lastturn` dense below 0, same sign as on MTRAG (same 254-piece left truncation).

## Mechanism
See the Mechanism section of `predictions/mtrag-turns.md`: a follow-up turn names nothing the index can match; a rewrite restores the referent; a 256-piece history window is dominated by the previous agent answer and drags retrieval back to passages already shown.
