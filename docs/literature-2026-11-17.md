# Literature for the FiQA lane (2026-11-17)

> The new-lab literature step ("a new lab, nothing run yet, always starts with a full read",
> `jobs/_scope-template.md`, 16 Nov 2026) is satisfied by copying. No separate lane ran. The rows below were read at
> **[F]** (full text) by scheduler lane `lab-rag-second-corpus-scope` and are copied from rag-retrieval-lab
> `docs/second-corpus-2026-11-17.md` (PR #55, origin/master 94863d7), with their rank and the table each number comes from.
> The Bruch NFCorpus row comes from rag-retrieval-lab `LITERATURE.md` (16 Nov read, [F]). The FiQA prediction
> (`predictions/fiqa-baselines.md`) uses nothing beyond these rows. Nothing here was re-read in this lane.

Ranks: **[F]** full text read; **[M]** measured from the downloaded file; **[S]** secondary source.

## Rows

| source | rank | where | what it says (as copied) |
|---|---|---|---|
| BEIR, Thakur et al., arXiv 2104.08663 | [F] | Table 1 | FiQA-2018 test: 648 queries, 57,638 docs, 2.6 judgments per query, **no title** column for FiQA |
| BEIR | [F] | Table 2 (nDCG@10) | FiQA: **BM25 0.236**, TAS-B 0.300, **BM25+CE 0.347** (cross-encoder rerank of the BM25 top-100) |
| BEIR | [F] | Table 9 (recall@100) | FiQA: BM25 0.539 |
| BEIR | [F] | App. E | FiQA data licence **not reported** by its authors |
| BEIR | [F] | Tables 1, 2 (NFCorpus, 16 Nov read) | NFCorpus BM25 0.325 nDCG@10. The gain function of BEIR's nDCG is not stated |
| Bruch et al., "An Analysis of Fusion Functions for Hybrid Retrieval", arXiv 2210.11934 | [F] | Table 2, FiQA row; §3.2 setup | Same **all-MiniLM-L6-v2** as our `dense`; RRF η = 60; BM25 **stemmed, k1 = 0.9, b = 0.4**; cutoff **1000** for FiQA. **Recall@1000**: Lex 0.720, **Sem 0.908**, TM2C2 0.907, RRF 0.904. **NDCG@1000**: Lex 0.315, **Sem 0.467**, TM2C2 0.496, RRF 0.464. Sem is not marked significantly different from RRF (no ∗), so on FiQA the field's RRF-vs-dense result is itself a null |
| Bruch et al. | [F] | Table 2, NFCorpus row (16 Nov read) | RRF recall@100 0.327 vs dense 0.320 (p < 0.01); their BM25 recall@100 0.255. Ours (untuned BM25): RRF 0.2989 vs dense 0.3115, BM25 0.2187. Opposite sign; hypothesis (untested): our weaker BM25 |
| Maia et al., "WWW'18 Open Challenge: Financial Opinion Mining and Question Answering", DOI 10.1145/3184558.3192301 | [F] | §2.2 | FiQA task 2 judgments are **implicit**: a question's answer posts, not assessor judgments. The source corpus has 57,640 docs (BEIR's packaging: 57,638) |
| Maia et al. | [F] | licence line | The CC BY 4.0 covers the paper, not the data |
| StackExchange content licence | [S] | — | the posts are StackExchange content, CC BY-SA. Not a claim the lane relies on |
| FiQA qrels file (`BeIR/fiqa-qrels` `test.tsv`, sha256 6adc2a64…) | [M] | counted by the scope lane | 1,706 of 1,706 grades are 1; 2.63 per query (mean), median 2 |

Power (computed by the scope lane from the committed NFCorpus per-query files, assuming the same spread): paired 95% CI
half-width at n = 648 is about **0.012** for the LLM-rerank Δ, **0.016** for BM25, **0.012** for RRF. These are lower bounds:
with about 2.6 relevant posts per query, per-query nDCG@10 is close to 0 or 1/log2(rank+1), so the spread is likely larger.
For the rerank's 200-query subset the half-width is about 0.022 (scope table, n = 200 column).

## What these rows let the FiQA lane claim, and what they do not

- **May claim**: the harness agrees, or disagrees, with Bruch T2's Sem row (same encoder, same cutoff, same 648 queries)
  on NDCG@1000 and Recall@1000. That is the calibration.
- **May claim**: the size of our untuned BM25's shortfall against Bruch's stemmed BM25 (Lex 0.315 / 0.720) and BEIR's
  BM25 (0.236 nDCG@10). It is a measured cost of the tokenizer, not a BM25 result.
- **May not claim**: matches or beats BEIR's BM25+CE (0.347). The first stage (BM25 top-100 vs our dense top-50), the
  reranker (cross-encoder vs listwise LLM) and the query set (648 vs our 200 subset) all differ. Direction only.
- **May not claim**: any statement about FiQA's licence beyond "not reported".
