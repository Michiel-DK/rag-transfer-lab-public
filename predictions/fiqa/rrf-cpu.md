# rrf-cpu

Per-run gate file. The full prediction is `predictions/fiqa-cpu-rederive.md`, committed in the same commit ("predictions: fiqa-cpu-rederive") before any run; this file copies the items that bear on this run.

## Prediction
`rrf` (registered method, `depth=1000, k=60, model=sentence-transformers/all-MiniLM-L6-v2`, recall@10/50/100/1000, nDCG@10/1000) re-run on CPU, 2 threads, through `experiments/ragexp_cpu.py`, fusing the fresh CPU dense ranking with BM25, vs committed `results/fiqa/scores/rrf.json`: differs on the same single query (6612 at nDCG@1000, 0.20468 → 0.20459), nothing else. `rrf-cpu − dense-cpu` equals −0.0800 at nDCG@10 to four decimals. Decider flip: more than one query differs, or that Δ moves by 0.001 or more at nDCG@10 or recall@50.

## Mechanism
RRF reads only ranks. The dense near-tie on 6612 that flips between the committed pass and a CPU pass changes that query's fused ranks and nothing else; BM25 has no float-order dependence here.
