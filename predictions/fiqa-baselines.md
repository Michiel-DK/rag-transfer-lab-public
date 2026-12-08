# fiqa-baselines

origin: {"kind": "operator", "url": null, "label": "operator 17 Nov 2026: a second rag corpus closer to the automations industries"}

Retrieval lane, written 2026-11-17 in the operator session, before any run. Reader question **C5**. Corpus: FiQA-2018 test (BEIR), 648 queries, 57,638 answer posts, binary implicit qrels (2.63 per query). Metrics: nDCG@10 (primary, binary gain), recall@50, recall@100, and NDCG@1000 / Recall@1000 for the Bruch comparison; paired bootstrap Δ vs `dense` (seed 42, 10,000 resamples).

## Prediction
0. **Calibration** (the point of this corpus). Our `dense` (MiniLM-L6, `max_seq_length=256`) reproduces Bruch T2's Sem row: NDCG@1000 0.467 and Recall@1000 0.908, each within ±0.02. Our untuned BM25 lands **below** Bruch's stemmed Lex row (0.315 / 0.720) and below BEIR's BM25 nDCG@10 0.236; the size of that gap is the measured cost of the untuned tokenizer the 16 Nov read flagged.
1. **Dense vs untuned BM25** (NFCorpus −0.049): transfers, larger. Δ(bm25 − dense) nDCG@10 point −0.10, range −0.16 to −0.05 (opinion-style answers, paraphrase-heavy).
2. **RRF vs dense** (NFCorpus null): the null transfers, as in Bruch T2 (RRF 0.464 vs Sem 0.467). CI straddles 0, point −0.005.
3. **LLM rerank of the dense top-50** (NFCorpus +0.089): transfers, CI lower bound above 0, point +0.07, range +0.03 to +0.12 (BEIR's BM25+CE 0.347 vs BM25 0.236 is the field's direction). Run on a **seeded random subset of 200 of the 648 queries** (seed 42, ids committed with the prediction), to keep `claude -p` volume to 200 listwise calls; report the subset's own dense number beside it.
4. **recall@50 frozen under rerank**: bit-identical to dense on the 200. Arithmetic; a move means a broken harness.
Kill clause: dense misses Bruch's Sem NDCG@1000 by more than 0.05 → the harness or the loader is wrong for this corpus; the post says so and no transfer claim is made.
Pre-registered split: queries with 1 relevant post vs 2+.

## Mechanism
FiQA answers are free-text opinion posts with little lexical overlap with the question, which favours dense over an untuned BM25 more than NFCorpus did. RRF adds nothing when one arm is far weaker (Bruch). A listwise judge reorders a fixed pool by reading it, which should not depend on the domain.
