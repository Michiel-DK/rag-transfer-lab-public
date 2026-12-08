# dense-cpu

Per-run gate file. The full prediction is `predictions/fiqa-cpu-rederive.md`, committed in the same commit ("predictions: fiqa-cpu-rederive") before any run; this file copies the items that bear on this run.

## Prediction
`dense` (registered method, `model=sentence-transformers/all-MiniLM-L6-v2`, recall@10/50/100/1000, nDCG@10/1000) re-run on CPU, 2 threads, through `experiments/ragexp_cpu.py`, vs committed `results/fiqa/scores/dense.json`: differs on exactly 1 of 648 queries (6612), at nDCG@1000 only (0.19935 → 0.19921); every mean moves by less than 0.0001; nDCG@10 and recall@10/50/100/1000 identical on all 648. `hyde − dense-cpu` equals `hyde − dense` at nDCG@10 (+0.0351) and recall@50 (+0.0408) to four decimals; `rerank-llm − dense-cpu` on the 200 equals +0.1454. A second cold CPU pass reproduces `dense-cpu` on 648 of 648 at every metric. Kill clause: it does not. Decider flip: more than one query differs from `dense`, or a posted Δ moves by 0.001 or more at nDCG@10 or recall@50.

## Mechanism
One near-tie far down one query's list flips order because the committed pass reduced the inner products in a different float order (another backend or thread count). Two CPU passes at the same thread count reduce in the same order and agree.
