# rerank-llm

Per-run gate file. The full prediction is `predictions/fiqa-baselines.md`, committed at 5f84ac8 before any run; this file copies the items that bear on this run.

## Prediction
Items 3 and 4, on the seeded 200-query subset (predictions/fiqa-rerank-subset.json): Δ nDCG@10 vs dense point +0.07, range +0.03 to +0.12, CI lower bound above 0; recall@50 bit-identical to dense on all 200.

## Mechanism
A listwise judge reorders a fixed pool by reading it, which should not depend on the domain; a permutation of the 50-doc pool cannot change what is in it.
