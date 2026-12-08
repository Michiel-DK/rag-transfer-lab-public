# Data licences for the public cut (2026-11-18)

What this repository publishes from each corpus, and the licence line that allows it. Read from the licence files
themselves on 2026-11-18 (revisions below). No corpus text, passage text or knowledge-base article is in this repository;
each loader downloads its corpus and sha-checks it (`ragexp/data.py`).

What the cut carries, per corpus: per-query score files (`results/**/scores/*.json`), run manifests, query orders
(query ids), rerank pools (doc ids) and judge grades (numbers), the committed predictions, and two kinds of model output
that `check` reads by sha256: HyDE passages for FiQA and Claude query rewrites for MTRAG / MTRAG-UN.

| corpus | licence, as the file states it | source file, line, revision | what the cut publishes | verdict |
|---|---|---|---|---|
| WixQA (KB, ExpertWritten, Simulated) | MIT. "Released under the **MIT License**. Cite “Wix.com AI Research” when using the data." | HF `Wix/WixQA` `README.md` line 16 (`license: mit`) and lines 125–126, dataset revision `d662dc42479c14e202eccd832f8c4b66a035c4cc` | query ids, doc ids, per-query scores, pools, grades | **allowed** with attribution (below) |
| MTRAG / MTRAG-UN (`IBM/mt-rag-benchmark`) | Apache License 2.0 | `LICENSE` lines 1–3 at commit `e0970de1b1207c2a9506adf238e6e1a22037e38a` (the commit the loader pins). The repo `README.md` and `corpora/README.md` at that commit state no separate data terms | task ids, passage ids, per-query scores; `results/mtrag/rewrite-claude.json` and `results/mtragun/rewrite-claude.json` (one reworded user utterance per task, at most 39 words; every raw `reply` is the JSON object only, at most 43 words) | **allowed**: a rewrite is a modified form of an Apache-2.0 utterance; redistributed with the licence named and the change stated (below) |
| FiQA-2018 (BEIR packaging) | `cc-by-sa-4.0` on the HF BEIR card. The BEIR repo itself disclaims: "we do not vouch for their quality or fairness, or claim that you have license to use the dataset" | HF `BeIR/fiqa` `README.md` lines 4–5, dataset revision `979c07a7cb5ccc6ca009792241fa1250b98055dd`; `beir-cellar/beir` `README.md` line 393 at `ef83d29307061c65d04b035b4f4e7c18bd8374af` | query ids, doc ids, per-query scores, pools, grades; `results/fiqa/rewrite/generations.json` (648 HyDE passages written by Haiku 5.5; no FiQA text field in the file) | ids and scores: **allowed** (no text). Passages: **allowed**, see the overlap check below |

⚠️ UNVERIFIED: the FiQA-2018 homepage (`sites.google.com/view/fiqa/`) returned no licence text to a plain fetch on
2026-11-18. That is not evidence that no licence exists; the cc-by-sa-4.0 above is the HF card's statement, not the
original authors'.

## FiQA HyDE passages: overlap check

The passages are model output, not FiQA text, so the FiQA licence reaches them only if they copy it. Checked on 2026-11-18,
locally, no model call: every 12-word run of each passage (lower-cased, `[a-z0-9]+` tokens) against every 12-word run of
the 57,638 FiQA corpus posts in the sha-pinned `fiqa.zip`. 3 of 648 passages share a run, each a stock phrase:

- 10596 / doc 316838: "the market maker buys at the bid and sells at the ask"
- 8537 / doc 411888: "the right but not the obligation to buy or sell an underlying asset" (the textbook option definition)
- 9188 / docs 393090, 434694: "held for productive use in a trade or business or for investment" (IRC §1031 wording)

At 8 words, 35 of 648 share a run. No passage reproduces a post. The file is published byte-identical: its sha256
`cecf4b1c149f5495b21b237463cf98b74ee0dfff98146b02e4d5037ca4d4fc5e` is pinned in `results/fiqa/manifests/hyde.json`, so
`check hyde` re-derives with no model call. Reopen if a longer verbatim run is found.

## Attribution

- **WixQA**: Cohen et al., "WixQA: A Multi-Dataset Benchmark for Enterprise Retrieval-Augmented Generation",
  arXiv 2505.08643. Data by Wix.com AI Research, MIT License.
- **MTRAG / MTRAG-UN**: Katsis et al., arXiv 2501.03468, `github.com/IBM/mt-rag-benchmark` at `e0970de`, Apache License 2.0.
  Changed here: `rewrite-claude.json` holds each task's final user turn reworded by `claude-haiku-5-5` with the MTRAG
  Fig. 5 prompt; ids and qrels are used unchanged.
- **FiQA-2018**: Maia et al., WWW'18 companion (FiQA challenge), in the BEIR packaging (Thakur et al., arXiv 2104.08663),
  cc-by-sa-4.0 per the HF `BeIR/fiqa` card.

Code in this repository: MIT (`LICENSE`).
