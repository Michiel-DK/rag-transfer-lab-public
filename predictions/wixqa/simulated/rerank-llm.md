# rerank-llm

Per-run gate file, WixQA-Simulated (pre-registered secondary set, reported separately, never pooled). The full prediction is `predictions/wixqa-baselines.md`, committed at 168833a before any run; this file copies the items that bear on this run.

## Prediction
Items 3 and 4, on all 200 queries: Δ nDCG@10 vs dense point +0.06, range +0.02 to +0.12, CI lower bound above 0; recall@50 bit-identical to dense on all 200.

## Mechanism
A listwise judge reorders a fixed pool by reading it, which should not depend on the domain; a permutation of the 50-doc pool cannot change what is in it.
