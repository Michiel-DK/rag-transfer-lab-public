# rrf-stem

Per-run gate file. The full prediction is `predictions/fiqa-stemmed-bm25.md`, committed in the same commit ("predictions: fiqa-stemmed-bm25") before any run; this file copies the items that bear on this run.

## Prediction
`Rrf(lexical="bm25-stem")`: RRF of a fresh CPU `dense` ranking (2 threads, `experiments/ragexp_cpu.py`) and `bm25-stem`, k 60, depth 1000. The decider, Δ nDCG@10 (rrf-stem − dense): point −0.015, range −0.040 to +0.010; Δ NDCG@1000 point −0.010, range −0.030 to +0.010 (Bruch: RRF 0.464 vs Sem 0.467). Leaning: the paired CI on nDCG@10 includes 0 (the flip is reached). A CI below 0: the hypothesis is refused. A CI above 0 (pre-registered by the lane): neither sentence fits, the wording is his. `rrf-stem − rrf` nDCG@10 +0.04 to +0.08 (point +0.06). Split (1 relevant post vs 2+): no direction.

## Mechanism
RRF rank-averages its parents. With the untuned BM25 0.24 NDCG@1000 below dense, the average hands back dense plus the weak parent's noise (the committed −0.0800). Bruch's BM25 sits 0.15 below dense and their RRF ties dense; if `bm25-stem` reaches Bruch's Lex row, the setup is Bruch's and the tie should reproduce. It may not: Bruch used Lucene's full analyzer and Anserini's BM25 (idf never negative); rank_bm25's Okapi floors negative idf with epsilon, and our tokenizer is an approximation.
