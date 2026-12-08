# bm25-lucene

Per-run gate file, WixQA-ExpertWritten (primary). The full prediction is `predictions/wixqa-hybrid-lucene.md`, committed in the same commit ("predictions: wixqa-hybrid-lucene") before any run; this file copies the items that bear on this run.

## Prediction
`Bm25Tuned(tokenizer="lucene", k1=1.5, b=0.75)`: `tokenize_lucene` (a-z0-9 runs, Lucene's 33 stop words out, Porter 1980) at rank_bm25's own k1 1.5, b 0.75, epsilon 0.25. The gate. Δ nDCG@10 vs `bm25` +0.00 to +0.05 (point +0.025), paired CI includes 0, leaning (the LESSONS reopen clause "beats `bm25` with a CI above 0" NOT reached, leaning; unsure whether the analyzer's share is larger at the committed parameters). Recall@50 vs `bm25` +0.02 to +0.08 (point +0.05), CI above 0, leaning. `bm25-lucene` − `bm25-stem` nDCG@10 +0.04 to +0.08 (point +0.06), CI wholly above 0. `bm25-lucene` − `dense` nDCG@10 −0.14 to −0.08 (point −0.11): "within 0.05 of dense" NOT reached. Kill: `bm25-lucene` nDCG@10 at or below `bm25`'s on ExpertWritten (point Δ ≤ 0): no RRF arm as evidence, the decider stays unmeasured.

## Mechanism
The parent lane measured the analyzer's share at Bruch's k1 0.9 / b 0.4 as +0.0236 nDCG@10 (CI includes 0) and +0.0525 recall@50 (CI above 0), and found that those parameters, not the analyzer, cost −0.0593 on this KB; on FiQA the parameters and the analyzer added up. At rank_bm25's own 1.5 / 0.75 (the committed `bm25`'s), the same analyzer share is the lean. A stemmed vocabulary of 19,518 against 70,169 changes the idf table more than k1 / b do, so the share may be larger here; b 0.75 normalises article length more, which row 0 says helps on this KB.
