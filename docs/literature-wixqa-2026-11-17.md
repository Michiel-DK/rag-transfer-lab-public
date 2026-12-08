# Literature for the WixQA lane (2026-11-17)

> The new-corpus literature step is done by copying, as the FiQA lane did (`docs/literature-2026-11-17.md`). The queue
> note says: "no separate `lab-rwx-lit-full-read`: copy the WixQA [F] rows from rag-retrieval-lab
> `docs/second-corpus-2026-11-17.md` into the repo's literature file before the prediction". The rows below were read
> at **[F]** (full text: WixQA, arXiv 2505.08643, all sections and appendices) by scheduler lane `lab-rag-second-corpus-scope`.
> They are copied from that doc (rag-retrieval-lab PR #55, origin/master 94863d7) with their rank. Nothing here was re-read
> in this lane. The WixQA prediction (`predictions/wixqa-baselines.md`) uses nothing beyond these rows and the NFCorpus /
> FiQA rows already in `LESSONS.md`.

Ranks: **[F]** full text read; **[A]** abstract or dataset card only; **[M]** measured from the downloaded file by the scope
lane; **est.** an estimate scaled from the NFCorpus anchor.

## Rows

| source | rank | where | what it says (as copied) |
|---|---|---|---|
| WixQA, Cohen et al., arXiv 2505.08643 (2025) | [F] [M] | §3, KB | 6,221 help-centre articles: 66% articles, 32% feature requests, 1% known issues [F]. Mean 2,270 chars, p90 5,452 [M]. Fields: title + contents (+ html) [M] |
| WixQA | [F] [M] | §3.2, §3.3 | ExpertWritten 200 [F] [M]: real customer queries to Wix's own support KB, answered by its support experts [F] §3.2. Simulated 200 [F] [M]: LLM-distilled from chatbot dialogues [F] §3.3. Synthetic 6,221 (GPT-4o-generated [F]) is not usable as a test set |
| WixQA | [F] [M] | App. A | Judgments: the list of article URLs the expert used for the answer [F], so no grade. ExpertWritten 1.29 per query [M]; 52 of 200 queries need more than one article [M] (paper: 27% [F]). Simulated 1.15 [M], 27 of 200 multi [M] (paper: 14% [F]) |
| WixQA | [F] | Tables 3–5 | GPT-4o-judged "context recall" at top-5 for BM25 and e5-large-v2: ExpertWritten 0.73 / 0.81. A model-judge metric on answer coverage, not nDCG or recall over the qrels. **No comparator for our metrics** |
| WixQA | [F] abstract, [A] HF card | licence | **MIT** for the KB and the datasets. Commercial use and copying allowed with the notice |
| WixQA | [F] §2, Table 1 | related sets | TechQA (IBM technotes, 600 test questions); Doc2Dial / MultiDoc2Dial (government-service documents, dialogue turns) |
| scope lane | est. | embed time | about 1–2 min on the laptop; most articles are clipped at 256 tokens (mean 2,270 chars), so rag-retrieval-lab nb 05's pooling question returns |

Power (scope lane, from the committed NFCorpus per-query files, assuming the same spread): the paired 95% CI half-width at
n = 200 is about **0.022** for the LLM-rerank Δ nDCG@10, **0.028** for BM25 and **0.021** for RRF. These are lower bounds. With
about one relevant document per query, per-query nDCG@10 is close to 0 or 1/log2(rank+1), so the spread is likely larger than
NFCorpus's. A null that "transfers" at WixQA's width says less than the same null at FiQA's. ExpertWritten and Simulated
differ (Simulated is LLM-distilled, §3.3 [F]), so a pooled run is a second analysis, not the primary one.

Files (sha256, `huggingface.co/datasets/Wix/WixQA`, fetched 2026-11-17 by the scope lane and again by this lane, same shas):
- `wix_kb_corpus/wix_kb_corpus.jsonl` 46b852c60b85fb1828e7c6118bb56ba796eba99120a6b69c6b984c06e1c5e1fe
- `wixqa_expertwritten/test.jsonl` a1bb6888a8394f980bc88f0d09b873fcd283ff4c9782600bc203f8103c2f1bad
- `wixqa_simulated/test.jsonl` 9a2b9f42c081467b3de5bd92511e770bca3cc7977f169526fd78dd3c985ac4a8

## What these rows let the WixQA lane claim, and what they do not

- **May claim**: per-finding transfer or not, from NFCorpus (and FiQA) to WixQA, on our own ruler (direction and Δ with its CI).
- **May not claim**: any match to a published number. There is none for nDCG@10 or recall@k over these qrels, so the absolute
  dense level has no calibration on this corpus. FiQA (`LESSONS.md`) is the harness calibration.
- **May not claim**: the ExpertWritten result holds on Simulated, or the reverse, without its own numbers. They are reported apart.
