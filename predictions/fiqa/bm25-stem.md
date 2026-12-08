# bm25-stem

Per-run gate file. The full prediction is `predictions/fiqa-stemmed-bm25.md`, committed in the same commit ("predictions: fiqa-stemmed-bm25") before any run; this file copies the items that bear on this run.

## Prediction
Tokens = `re.findall(r"[a-z0-9]+", text.lower())` (an approximation of Lucene's StandardTokenizer), minus Lucene's 33-word `EnglishAnalyzer` stop set, each through the Porter (1980) stemmer, then `BM25Okapi(k1=0.9, b=0.4)`; queries the same way. NDCG@1000 0.29 to 0.33 (point 0.31; Bruch Lex 0.315), Recall@1000 0.68 to 0.74 (point 0.72; Bruch 0.720), nDCG@10 0.21 to 0.25 (point 0.23; BEIR stemmed BM25 0.236). Calibration against Bruch's Lex row inside the baselines' CI half-widths (about 0.02 / 0.03): unsure, leaning yes. The tokenizer's share (`bm25-stem` − `bm25-params`) is at least twice the parameters' share (`bm25-params` − `bm25`) on NDCG@1000. Kill: NDCG@1000 at or below the untuned 0.2345 (the stemmer or the stop set broke the tokens; no RRF arm is then run as evidence).

## Mechanism
FiQA questions and answer posts are written by different people and inflect the same word differently; `.lower().split()` also leaves punctuation glued to tokens. Stemming and stripping punctuation decide whether a query term matches a post's term at all, which k1 and b cannot. That is most of the gap between our untuned BM25 and Bruch's Lucene BM25.
