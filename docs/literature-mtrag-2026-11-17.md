# Literature for the mtrag-turns lane (2026-11-17)

> The literature step (rule of 16 Nov 2026) is satisfied by the scope's [F] read. The MTRAG and MTRAG-UN rows below are
> copied from `docs/conversational-support-scope-2026-11-17.md` §6 (PR #2, merged at 8d4e7ff), where scheduler lane
> `lab-rag-conversational-support-scope` read both papers in full. The prediction `predictions/mtrag-turns.md` leans on three
> things beyond those rows, and this lane read them at [F] before writing it: §5.2, App. C.1 and Figure 5 of the MTRAG paper
> (arXiv 2501.03468v-latest PDF, sha256 `4eec644eca0fc2199e4fd8fd8fee9156592d99392441e05e6db269a617ec3b8e`, fetched
> 2026-11-17). The [M] rows were counted by this lane from the release at `IBM/mt-rag-benchmark` e0970de.

Ranks: **[F]** full text read; **[M]** measured from the downloaded files; **[S]** secondary.

## Copied from the scope (§6), unchanged

| id + date | rank | setup | n | metric as written | headline numbers (ref) | what our runs must match | comparable to ours |
|---|---|---|---|---|---|---|---|
| MTRAG, 2501.03468, Jan 2025 (TACL 13:784) | [F] | humans converse with an ELSER + Mixtral-8x7B agent, repair passages and answers; 4 corpora, 512-token passages, stride 100 | 110 conv, 842 tasks, 777 retrieval tasks | Recall, nDCG @1,3,5,10 (BEIR); RB_alg, RB_llm, RL_F conditioned on answerability | T3 BGE-base LT → RW nDCG@10 0.30 → 0.38, R@10 0.38 → 0.47; BM25 0.21 → 0.25; Elser 0.49 → 0.54. T4 Elser RW R@5: turn 1 0.89 (n=102), later 0.47 (n=675), non-standalone 0.42 (n=120). T15 Elser per domain nDCG@10 LT/RW: FiQA 0.45/0.52, Govt 0.49/0.56, Cloud 0.47/0.48 | passage-level index, the released LT/RW query files, BEIR scoring | direction yes; level no (MiniLM-256 vs BGE-512) |
| MTRAG-UN, 2602.23184, Feb 2026 (ACL Findings 2026) | [F] | as MTRAG; +Banking, Telco (~1k pages per sector, several companies); one task per conversation, biased against turn 1 (8%) | 666 tasks; 468 retrieval | as MTRAG; underspecified judge (96.2% acc. on 80) | T2 macro nDCG@10 LT/RW: BM25 0.31/0.39, BGE 0.26/0.40, Granite R2 0.32/0.42, Elser 0.40/0.51; Banking R@5 0.32, Telco 0.39 vs ~0.52 for the rest (§3.2) | 6 domains; only 4 are released | no (release ≠ paper set) |

Also from the scope (§3a, [M]): MTRAG's FiQA document-level corpus is the BEIR FiQA (57,638 ids, identical text); the
passage-level file splits 2,417 posts into 2–10 passages, ids `<beir id>-<start>-<end>`, every qrel target maps to a BEIR
doc. The repo README's corpus table is mislabelled; paper T2 gives FiQA 57,638 / 61,022, Govt 7,661 / 49,607, Cloud
8,578 / 72,442 documents / passages.

## Read at [F] by this lane (MTRAG paper, beyond the scope's rows)

| where | what it says |
|---|---|
| §5.2 | Full conversation as the query "consistently under-performed", "often causing the retriever to bring back the same passages over and over. The most effective strategy was just using the last user turn." No number is given. |
| §5.1 | Retrievers: BM25, BGE-base 1.5 (dense), Elser (sparse); metrics Recall and nDCG @1, 3, 5, 10 (BEIR). |
| T3, full rows | BM25 LT R@5 0.20, R@10 0.27, nDCG@10 0.21 → RW 0.25, 0.33, 0.25. BGE-base 1.5 LT 0.30, 0.38, 0.30 → RW 0.37, 0.47, 0.38. Elser LT 0.49, 0.58, 0.49 → RW 0.52, 0.64, 0.54. All four corpora pooled (CLAPNQ included). No CIs. |
| T4 | Elser with rewrite, R@5: turn 1 (102) 0.89, > turn 1 (675) 0.47; standalone (555) 0.48, non-standalone (120) 0.42; CLAPNQ 0.56, FiQA 0.50, Govt 0.56, Cloud 0.47. |
| App. C.1 | The rewrite is "the prompt of Figure 5" sent to Mixtral 8x7B Instruct, "only a reference implementation, and better ones could be obtained with larger models". |
| Figure 5 (image; transcribed from the embedded figure) | "Given the following conversation, please reword the final utterance from the user into a single utterance that does not need the history to understand the user's intent. Output in proper JSON format indicating the "class" (standalone or non-standalone) and the "reworded version" of the last utterance. Use this format: {"class": "type of last utterance", "reworded version": "the last utterance rewritten into a standalone question, IF NEEDED"}. ⏎⏎ In your rewording of the last utterance, do not do any unnecessary rephrasing or introduction of new terms or concepts that were not mentioned in the prior part of the conversation. Be minimal, by staying as close as possible to the shape and meaning of the last user utterance. If the last user utterance is already clear and standalone, the reworded version should be THE SAME as the last user utterance, and the class should be 'standalone'. ⏎⏎ {{conversation}} ⏎ ASSISTANT:" |

## Measured by this lane from the release (e0970de) [M]

| what | count |
|---|---|
| answerable retrieval tasks with qrels (released `*_lastturn.jsonl` = `qrels/dev.tsv` query ids) | FiQA 180, Govt 201, Cloud 188; **n = 569** |
| turn 1 / later turns | FiQA 24 / 156, Govt 25 / 176, Cloud 25 / 163; **74 / 495** |
| Multi-Turn enrichment (`generation_tasks/reference.jsonl`) | Follow-up 129 + 156 + 135 = **420**; Clarification 27 + 20 + 28 = **75**; N/A = the 74 turn-1 tasks |
| `questions` rebuilt from `reference.jsonl` `input` as `"\n".join("\|user\|: " + text)` | equals the released `*_questions.jsonl` text on 569 of 569 |
| turn-1 tasks where `lastturn`, `questions`, `history` and the released Mixtral rewrite are the same string | 74 of 74 |
| released Mixtral rewrite identical to `lastturn` | 151 of 569 (FiQA 42, Govt 48, Cloud 61) |
| `history` (user and agent turns, the repo script's `\|speaker\|: text` lines) over 256 MiniLM word pieces | FiQA 123, Govt 124, Cloud 125 (**372 of 569**); median 478 / 393 / 449, max 1,965 |
| `lastturn` / `questions` / Mixtral `rewrite` over 256 word pieces | 0 / 0 / 0 (max 51 / 210 / 61) |
| passages | FiQA 61,022, Govt 49,607, Cloud 72,442 (= paper T2); 0 id collisions across domains; every qrel target in its domain's index (535, 521, 494 rows) |
| MTRAG-UN released subset with qrels | FiQA 58, Govt 105, Cloud 86 (**249**); turn 1: 5 / 4 / 5; no task id shared with MTRAG; **no released rewrite file** |

## From the rag lab's LESSONS (named, not deciding an arm here)

| row | where | what |
|---|---|---|
| `query-prf` | rag-retrieval-lab `LESSONS.md`, origin/master 94863d7 | dense-PRF null on NFCorpus nDCG@10: Δ −0.0048, CI [−0.0162, +0.0067]; only recall@300 moved. Per-query Δ SD 0.104 (the power input below). |
| `query-rewrite` | rag-retrieval-lab branch `sched/lab-rag-query-rewrite` 035f8f6, draft PR #56 (reported, not merged) | Haiku 5.5 via `claude -p`: HyDE +0.0442 [+0.0304, +0.0581], Query2doc +0.0354 [+0.0163, +0.0545] nDCG@10 on NFCorpus, $0.1132 for 323 calls; contamination untested; `MAX_THINKING_TOKENS=0` did not stop thinking (58,930 thinking tokens). Its cached-generation pattern (sequential, checkpointed, sha-pinned, $2 guard) is reused here. |

## What these rows let the lane claim, and what they do not

- **May:** our own paired Δs on MTRAG's released tasks; "same direction as MTRAG T3/T4" or "opposite direction".
- **May not:** set any number of ours beside T3/T4/T15 as "matches" or "beats": the encoder (MiniLM-L6, 256 word pieces vs
  BGE-base / Elser at 512), the corpus set (CLAPNQ out) and the BM25 (untuned, no stemming) all differ.
- **May not:** compare the MTRAG-UN held-out numbers with MTRAG-UN T2 (6 domains there, 4 released, 3 used here).

## Added 2026-11-18 by lane `mtrag-eval-compare`: SemEval-2026 Task 8 overview [F]

PDF `https://aclanthology.org/2026.semeval-1.447.pdf`, fetched 2026-11-18, sha256 `fb78e18883321a37ab057a2ca657867487882098ea8d4f3423abf42fa263fc07`;
all 18 pages read, text via `pdftotext`, the per-domain heatmap (Fig. 4) read from the rendered page. Page numbers are the
proceedings' 3673–3690.

| id + date | rank | setup | n | metric as written | headline numbers (ref) | what our runs must match | comparable to ours |
|---|---|---|---|---|---|---|---|
| SemEval-2026 Task 8 MTRAGEval overview, Rosenthal et al., `2026.semeval-1.447`, Jul 2026 | [F] | Subtask A: retrieve 10 passages for the last user turn; hidden test = MTRAG-UN tasks of the 4 original domains (CLAPNQ, FiQA, Govt, Cloud); MTRAG as train/dev; Mixtral-8x7B banned as a system component; 38 teams in A | 507 tasks (285 answerable, 47 partial, 97 unanswerable, 78 underspecified); A scores the **332** answerable + partial (§3.2, §2.1) | nDCG@5 (ranking) and Recall@5 / @10 as in MTRAG, 4-domain pooled (§5, Table 4); **no nDCG@10 for the test set** | T4: best AILS-NTUA nDCG@5 **0.578**, R@5 **0.622** (Sparse: 5 rewrites of the query, Elser-v1, Cohere rerank, weighted RRF); 2nd uva-irlab-conv 0.548 / 0.603; 12th UTRAG 0.486 / 0.518; baselines Elser 0.480 / 0.521, BGE-base 1.5 0.390 / 0.425, BM25 0.354 / 0.388 (Table 4 does not state their query; Table 1's last-turn baselines are on MTRAG, not on this test set). Fig. 4 per domain nDCG@5, best team: ClapNQ 0.63, Govt 0.63, FiQA 0.46, Cloud 0.54 (AILS-NTUA); FiQA is "uniformly the hardest" (§6.1). Fig. 4 has **no baseline rows**, T4 has **no per-domain columns** | direction only: query rewriting helps and the best systems did it (§1, §6.1, §9); sparse beat dense in their baselines (§6.1) | **Task set: yes, with a cut difference.** §3.2: "In MTRAGEval, we only keep the original MTRAG domains (CLAPNQ, FiQA, Govt, Cloud) consisting of 507 tasks: 285 answerable, 47 partially answerable, 97 unanswerable, and 78 underspecified." 285 + 47 = 332 = the qrels count of the release (scope §2); 507 = its generation-task count. The paper does not say "the released part" in words; the counts match. **Number: no.** Ours is nDCG@10 on FiQA + Govt + Cloud (249 of the 332); the paper reports nDCG@5 and Recall@5 pooled over 4 domains including CLAPNQ; the only per-domain figure is nDCG@5 for teams (Fig. 4), and our scores files hold `ndcg@10`, `recall@5/10/50`, not `nDCG@5`. The one shared metric, Recall@5, is pooled over a different domain set |

What the overview says that bears on the showcase (each with its place):

- **Rewriting won retrieval.** "The consistent theme across top performers is the use of query rewriting to resolve coreferences and
  produce self-contained queries prior to retrieval" (§6.1); "In Subtask A, reranking and query rewriting were important" (§9).
  The winner ran 5 rewrites per query, one retriever each, then fused (§8.1). Direction matches our rows 1–3 and the held-out
  row 10; no size is given for the rewrite alone.
- **Many systems are hurt by non-standalone queries.** Fig. 5 (Δ nDCG@5 non-standalone − standalone per team): "the majority
  of Subtask A systems are hurt by coreference-dependent queries", five teams show a meaningful positive delta; "ragtum's pattern on standalone questions (+0.058) suggests overly aggressive query
  rewriting - knowing when to not rewrite is also important" (§6.1). Our standalone / non-standalone split (held-out:
  standalone +0.0037 for the Claude rewrite, n = 37) points the same way: nothing to gain from rewriting those.
- **Ensembles / fusion.** Hybrid was the most common retriever (18 of 38 teams), but two of the top three were sparse; the
  winner reports hybrid and LLM reranking "hurt the main metrics" for it (§6.1, §8.1). In B and C the top teams ran
  multi-model ensembles with a judge picking the answer (§6.2, §9).
- **Retrieval errors compound.** Teams in both B (gold passages) and C (own retrieval) lost about 0.20 H-Mean on average, e.g.
  AILS-NTUA 0.770 → 0.541; best B 0.783, best C 0.586 (§6.4, Tables 5–6). Retrieval rank did not predict C rank: GenAIus won C
  after a mid-table A (the paper gives its A rank as 11 in §6.4, 8 in §6.3 and 10 in Table 4; not used here).
- **Unanswerable / underspecified.** 13 of 26 B teams scored zero on underspecified questions, including the top ones (§7).

Not comparable, stated once: the Table 4 numbers are nDCG@5 / Recall@5 over four domains; our held-out rows are nDCG@10 over
three. Reported side by side only as a reading aid, never as "matches" or "beats" (Recall@5, pooled 4 domains vs ours pooled
3 domains, `results/mtragun/turns-summary.json`): theirs BM25 0.388, BGE-base 0.425, Elser 0.521, best system 0.622; ours
lastturn BM25 0.224, dense 0.226, rrf 0.286, rewrite-claude BM25 0.298, dense 0.339, rrf 0.367.
