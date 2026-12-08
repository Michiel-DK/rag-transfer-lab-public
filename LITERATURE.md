# Literature

Only what this lab ran against. Each row: the source, the claim tested, the run that tested it, and what held.
Full rows and their ranks: `docs/literature-2026-11-17.md`.

| source | claim tested | run | held? |
|---|---|---|---|
| Bruch et al., arXiv 2210.11934, Table 2, FiQA row [F] | MiniLM-L6 dense on FiQA: NDCG@1000 0.467, Recall@1000 0.908 (calibration) | `dense` (fiqa) | **Reproduces**: 0.4728 / 0.9067, gaps +0.0058 / −0.0013, inside each CI half-width. |
| Bruch et al., Table 2, FiQA row [F] | RRF ties dense on FiQA (0.464 vs 0.467 NDCG@1000) | `rrf` (fiqa) | **Opposite**: our RRF 0.4119 vs dense 0.4728, Δ −0.0609, CI excludes 0. Their BM25 is stemmed (Lex 0.315); ours is untuned (0.2345). Hypothesis (untested): the weaker BM25. |
| BEIR, arXiv 2104.08663, Table 2 [F] | BM25 nDCG@10 0.236 on FiQA; a reranker over a first stage lifts it (BM25+CE 0.347) | `bm25`, `rerank-llm` (fiqa) | Our untuned BM25 is 0.1591 (−0.077). The rerank direction holds (+0.1454 over dense on 200 queries). The first stage, the reranker and the query set all differ, so no matches/beats claim. |
| HyDE, Gao et al., arXiv 2212.10496 v1, A.1.5 and Table 2, FiQA column [F] (`docs/literature-rewrite-2026-11-17.md`) | A hypothetical answer passage in front of an unsupervised dense encoder lifts FiQA nDCG@10 (Contriever 24.5 → HyDE 27.3) | `hyde` (fiqa) | **Direction holds** on our MiniLM-L6: +0.0351 nDCG@10, CI [+0.0218, +0.0491] (0.3687 → 0.4038). Different encoder (supervised MiniLM, already above every Table 2 FiQA row), LM and N, so no matches/beats claim. |
