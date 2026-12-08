# rrf-stem

Per-run gate file, WixQA-ExpertWritten (primary). The full prediction is `predictions/wixqa-stemmed-bm25.md`, committed in the same commit ("predictions: wixqa-stemmed-bm25") before any run; this file copies the items that bear on this run.

## Prediction
`Rrf(lexical="bm25-stem")`: RRF of a fresh CPU `dense` ranking (2 threads, `experiments/ragexp_cpu.py`, as the committed WixQA `dense` was made) and `bm25-stem`, k 60, depth 1000. The decider, Δ nDCG@10 (rrf-stem − dense) on ExpertWritten: point +0.07, range +0.02 to +0.11; recall@50 +0.02 to +0.06. Leaning: the paired CI lies wholly above 0 (the flip is reached: hybrid beats dense). A CI that includes 0: dense only, hybrid a null here too. A CI below 0: hybrid costs. `rrf-stem` − `rrf` nDCG@10 +0.01 to +0.05 (point +0.03). Split (1 article n 148 vs 2+ n 52): no direction.

## Mechanism
RRF rank-averages its parents. On WixQA dense leads the untuned BM25 by only 0.135 and the untuned fusion already leaned positive (+0.0439, p = 0.074); a lexical parent about 0.07 closer should push the average above dense, because the parents disagree on which articles to rank first and RRF rewards articles both rank high. It may not: if the stemmed BM25 gains on the queries dense already answers, the fusion adds nothing new and the null stands.
