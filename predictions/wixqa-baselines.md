# baselines

origin: {"kind": "operator", "url": null, "label": "operator 17 Nov 2026: a second rag corpus closer to the automations industries"}

Retrieval lane, written 2026-11-17 by `lab-rag-second-corpus-scope`, before any run. Reader question **C5**. Corpus: WixQA-ExpertWritten, 200 real customer queries, 6,221 help-centre articles, binary qrels (1.29 relevant per query; 52 of 200 queries need more than one article). Metrics: nDCG@10 (binary gain, `ragexp/metrics.py` unchanged), recall@10, recall@50, judged@10 (share of the top 10 that is in the qrels), paired bootstrap Δ (seed 42, 10,000 resamples) in query-file order.

## Prediction
Per NFCorpus finding, a direction:
1. **Dense vs untuned BM25** (NFCorpus: BM25 −0.049). **Unsure, leaning the gap shrinks.** Help-centre queries name product features and error terms that BM25 matches literally. Δ(bm25 − dense) point −0.02, range −0.08 to +0.04.
2. **RRF vs dense** (NFCorpus: −0.007, null). **The null transfers**: CI straddles 0, point +0.01. If BM25 is closer to dense here, RRF has more to add, so a CI above 0 is the way this one can fail.
3. **LLM rerank of the dense top-50** (NFCorpus: +0.089, CI [+0.071, +0.106]). **Transfers**: CI lower bound above 0, point +0.06, range +0.02 to +0.12.
4. **recall@50 frozen under rerank**: bit-identical to dense on all 200 queries. This is arithmetic. A move means a broken harness.
5. **Absolute level**: dense nDCG@10 between 0.25 and 0.55 (no published comparator; the paper reports only judged context recall at top-5).
Kill clause: dense nDCG@10 < 0.10 or median judged@10 < 0.1 on dense means the qrels cannot carry an nDCG comparison on this corpus. The post then says so and reports recall@50 only.
Pre-registered split: the 148 single-article vs the 52 multi-article queries; and WixQA-Simulated (n = 200) as a secondary set, reported separately.

## Mechanism
Dense beats untuned BM25 on NFCorpus because medical paraphrase defeats exact tokens. Support queries reuse the product's own vocabulary, which helps BM25. A listwise LLM judge reorders a fixed pool by reading it, and that should not depend on the domain. With about one relevant article per query, nDCG@10 behaves close to reciprocal rank, so a rerank gain appears as the right article moving up. Article bodies are long (mean 2,270 chars) and clipped at 256 tokens, which hurts dense where the answer sits below the first screen.
