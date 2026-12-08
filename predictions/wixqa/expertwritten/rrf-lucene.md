# rrf-lucene

Per-run gate file, WixQA-ExpertWritten (primary). The full prediction is `predictions/wixqa-hybrid-lucene.md`, committed in the same commit ("predictions: wixqa-hybrid-lucene") before any run; this file copies the items that bear on this run.

## Prediction
`Rrf(lexical="bm25-lucene")`: RRF of a fresh CPU `dense` ranking (2 threads, `experiments/ragexp_cpu.py`, as the committed WixQA `dense` was made) and `bm25-lucene`, k 60, depth 1000. Run only when the gate (`bm25-lucene` nDCG@10 above `bm25`'s on ExpertWritten) passes. The decider, Δ nDCG@10 (rrf-lucene − dense) on ExpertWritten: point +0.05, range +0.00 to +0.10; recall@50 +0.01 to +0.06. Leaning: the paired CI includes 0 (the flip is NOT reached: dense only, hybrid a null here too, whatever the BM25). A CI wholly above 0: the flip is reached (hybrid beats dense). A CI wholly below 0: hybrid costs. `rrf-lucene` − `rrf` nDCG@10 +0.00 to +0.04 (point +0.015), CI includes 0, leaning. Split (1 article n 148 vs 2+ n 52): no direction.

## Mechanism
RRF rank-averages its parents. The untuned fusion already stood at +0.0439 [−0.0048, +0.0934] (p = 0.074) against dense. On FiQA the fusion's move from `rrf` to `rrf-stem` (+0.0785) tracked the lexical parent's gain about one to one; here the parent's expected gain is about +0.025, so the fusion moves about +0.01 to +0.03 and its CI, about ±0.05 wide on 200 queries with 1.29 judgments each, straddles 0. It may not: dense recall@50 is 0.8975, so RRF's room is in ordering a pool that already holds the answer, where a lexical parent that ranks exact product terms first can lift single-article queries (148 of 200) that dense ranks second or third.
