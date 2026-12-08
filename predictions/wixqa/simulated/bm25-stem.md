# bm25-stem

Per-run gate file, WixQA-Simulated (secondary, never pooled with ExpertWritten). The full prediction is `predictions/wixqa-stemmed-bm25.md`, committed in the same commit ("predictions: wixqa-stemmed-bm25") before any run; this file copies the items that bear on this run.

## Prediction
`Bm25Tuned(tokenizer="lucene")`: `tokenize_lucene` (a-z0-9 runs, Lucene's 33 stop words out, Porter 1980), k1 0.9, b 0.4. Δ nDCG@10 vs `bm25` +0.04 to +0.10 (point +0.07); recall@50 Δ vs `bm25` +0.05 to +0.12. So `bm25-stem` − `dense` nDCG@10 −0.10 to −0.03 (point −0.065): the reopen line's "within 0.05 of dense" (read on the point, Δ ≥ −0.05) is NOT reached, leaning, unsure. Kill: Δ nDCG@10 vs `bm25` ≤ 0 on ExpertWritten (the analyzer broke the tokens): no RRF arm as evidence. On Simulated (secondary): the same directions and ranges as ExpertWritten (dense 0.4354, bm25 −0.1329, rrf +0.0315 there); it does not move the decider.

## Mechanism
Under `.lower().split()` punctuation stays glued to tokens ("payments:", "site?"), so query words miss the article's word; stemming joins inflections. FiQA's tokenizer share was +0.0723. Support questions share the articles' product vocabulary, so stemming may add less than on FiQA; the split of glued tokens and the stop set may add more on long articles.
