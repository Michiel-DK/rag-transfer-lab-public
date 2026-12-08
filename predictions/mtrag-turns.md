# mtrag-turns

origin: {"kind": "operator", "url": null, "label": "operator 17 Nov 2026: conversational support agent as a measured showcase"}

Retrieval lane, written 2026-11-17 by scheduler lane `lab-rag-mtrag-turns`, before any run and before any rewrite call.
Reader question **C5**. Literature: `docs/literature-mtrag-2026-11-17.md` (the scope's [F] MTRAG / MTRAG-UN rows, plus
§5.2, App. C.1 and Fig. 5 read at [F] by this lane). Lessons: rag-retrieval-lab `query-prf` (null on NFCorpus) and
`query-rewrite` (Haiku HyDE +0.044 on NFCorpus, draft PR #56). Neither decides an arm here: PRF reads the top hits, not the
history, and both ran on single-turn NFCorpus. MTRAG [F] already decides two directions (rewrite > last turn on every
retriever, T3; full conversation < last turn, §5.2). So this lane measures sizes on our ruler. It does not ask whether
rewriting helps.

## Data and ruler

- `IBM/mt-rag-benchmark` at **e0970de1b1207c2a9506adf238e6e1a22037e38a** (Apache-2.0). Passage-level corpora FiQA
  (61,022), Govt (49,607), Cloud (72,442). CLAPNQ is out. Every file is fetched from `raw.githubusercontent.com` at that
  commit into its own empty directory, sha256-pinned in `ragexp/data.py`, extracted files pinned too. Nothing is committed.
- **One index per domain**, as MTRAG indexes each collection separately. Corpora `mtrag/fiqa`, `mtrag/govt`,
  `mtrag/cloud`. `Doc.full` = title + text, as on every corpus here. Passage ids are kept as `<docid>-<start>-<end>`.
- Tasks: the released `mtrag-human/retrieval_tasks/<d>/<d>_lastturn.jsonl` ids, in file order, all with qrels in
  `qrels/dev.tsv` (grade 1): FiQA 180, Govt 201, Cloud 188, **n = 569** (74 turn 1, 495 later).
- Retrievers, copied unchanged: `dense` (all-MiniLM-L6-v2, `max_seq_length = 256`: **a handicap** against 512-token
  passages, which the paper's BGE-base and Elser read in full), untuned `bm25` (`.lower().split()`), `rrf` (k = 60,
  depth 1000). One thin method, `turns`, swaps each query's text for the arm's variant and then calls the unchanged
  retriever on that domain's corpus.
- Metrics: **nDCG@10 (primary)**, recall@5, recall@10, recall@50 (`ragexp/metrics.py` unchanged, binary gain), passage level.
- Comparisons: paired bootstrap Δ vs `lastturn`, seed 42, 10,000 resamples. The pooled n = 569 vector is the three
  domains' per-query scores concatenated in a fixed order (FiQA, Govt, Cloud; each in its `lastturn` file order), by
  `experiments/mtrag_turns.py` with `ragexp.compare`'s bootstrap. Per-domain `ragexp diff` gives the per-domain rows.
- **FiQA anchor** (`mtrag/fiqa-doc`): the 180 FiQA tasks scored on the BEIR FiQA doc index (the existing `fiqa` loader's
  57,638 posts, same sha pins), qrels collapsed to the parent doc id (`<docid>-<start>-<end>` → `<docid>`, de-duplicated).
  It re-embeds 57,638 posts under its own cache dir. That number sits beside our FiQA calibration (dense nDCG@10 0.3687 on
  BEIR's 648 queries), never beside MTRAG's tables.

## Arms (one query string per task, the same string for all three retrievers)

1. `lastturn`: the released `*_lastturn.jsonl` text, verbatim (it carries the `|user|: ` tag). $0.
2. `questions`: the released `*_questions.jsonl` text, verbatim (all user turns, `\n`-joined, no agent turns). $0.
3. `history`: user and agent turns up to and including turn k, in the format of the repo's
   `scripts/conversations2retrieval.py` with `-t 0` (`|<speaker>|: <text>` lines joined by `\n`), built from
   `generation_tasks/reference.jsonl` `input` (same task ids). **Truncation, fixed here:** 372 of 569 histories exceed
   MiniLM's 256 word pieces, and MiniLM cuts from the right, which would drop the current question. So the history is
   **cut from the left** to its last **254 word pieces** (256 minus [CLS]/[SEP]), using the MiniLM tokenizer, and the
   cut moves forward to the next word start (never inside a `##` piece). BM25 and RRF get the same truncated string.
   $0.
4. `rewrite-mixtral`: the released `*_rewrite.jsonl` text, verbatim (the paper's Mixtral-8x7B rewrite, App. C.1). $0.
5. `rewrite-claude`: one rewrite per task, Haiku 5.5 via `claude -p --model claude-haiku-5-5` (subscription, no key
   money), sequential, checkpointed, cached to `results/mtrag/rewrite-claude.json` with every call's model id and token
   counts, pinned by sha256 in each run's params and never regenerated. `check` re-derives every number with no model call.
   - Prompt: MTRAG Fig. 5, verbatim (transcribed in the literature file), with `{{conversation}}` = the **full,
     untruncated** `history` string of arm 3 (all turns up to k, `|user|:` / `|agent|:` lines).
   - System prompt (replaces Claude Code's default): `You rewrite conversational search queries. Reply with the JSON
     object only.` No tools, no settings, no MCP, an empty working directory, `MAX_THINKING_TOKENS=0` (thinking tokens are
     recorded per call, since the last lane found the variable did not stop thinking).
   - Parse: the first `{...}` object in the reply, JSON, key `"reworded version"` (string, non-empty after whitespace
     collapse). The `"class"` value is stored. Up to 2 retries on a failed call or a parse failure. A task that still
     fails falls back to its `lastturn` text; the count is reported.
   - Scored text: `|user|: ` + the reworded version, so the speaker tag matches the released `lastturn` and Mixtral
     files and the Claude-vs-Mixtral contrast measures the wording, not the tag.
   - 569 calls; $2 ceiling (list price as `claude -p` reports it) across this file **and** the held-out file together,
     with the budget guard of the query-rewrite lane (stop before spent + 3 × the costliest call crosses it). A key run
     needs an operator go; this lane does not make one.

## Prediction (dense is the decider retriever; bm25 and rrf are reported beside it)

Pooled n = 569 unless said; nDCG@10.

- **Levels.** `lastturn`: dense 0.25 (0.17–0.33); bm25 0.14 (0.08–0.21); rrf − dense −0.02 (−0.07 to +0.03), unsure
  (on FiQA RRF lost to dense by 0.080 because our BM25 is weak; Govt and Cloud carry product and agency terms where BM25
  should be relatively stronger).
- **`rewrite-mixtral` − `lastturn`**: dense **+0.07 (+0.03 to +0.11)**, CI above 0 (T3 BGE +0.08); bm25 +0.04
  (+0.01 to +0.08), CI above 0 (T3 BM25 +0.04); rrf +0.05 (+0.02 to +0.09). recall@5 and recall@10 move the same way.
- **`rewrite-claude` − `lastturn`**: dense **+0.08 (+0.04 to +0.12)**, CI above 0; bm25 +0.05; rrf +0.06.
- **`rewrite-claude` − `rewrite-mixtral`** (the decider's first condition): **unsure, leaning a small gain**: dense
  point **+0.01 (−0.02 to +0.04)**. Haiku 5.5 is a far stronger model than Mixtral-8x7B, but Fig. 5 asks for a minimal
  rewrite, and the Mixtral rewrite already leaves 151 tasks (all 74 turn-1 tasks among them) unchanged. A CI that excludes 0
  either way flips the "which rewriter" half of the decider.
- **`questions` − `lastturn`**: unsure. dense +0.01 (−0.04 to +0.05); bm25 +0.03 (−0.01 to +0.07) (earlier questions add
  the topic's terms, which BM25 can match; for dense they also dilute the current question).
- **`history` − `lastturn`**: **below**, as MTRAG §5.2 says, now with a number. dense **−0.04 (−0.09 to −0.005)**, CI
  below 0; bm25 −0.03 (−0.08 to +0.02); rrf −0.03. Mechanism: the tail window is mostly the previous agent answer,
  which was written from the previous turn's passages, so it pulls retrieval back toward them.
- **Turn 1 vs later turns** (the card's "follow-up turns cost X"). X = mean nDCG@10 of `lastturn` dense on turn 1
  (n = 74) minus on turns > 1 (n = 495). These are **different queries**, so X is a between-group gap with a **two-sample
  bootstrap** CI (each group resampled with replacement, seed 42, 10,000), not a paired Δ. Prediction: **X = +0.18
  (+0.08 to +0.30)**, CI above 0 (T4: Elser R@5 0.89 vs 0.47 even with the rewrite). The same gap under `rewrite-mixtral`
  and `rewrite-claude` stays above 0, at about +0.12 (+0.03 to +0.25): later turns are harder for more reasons than
  missing context.
- **"A rewrite recovers Y"**: Y = Δ(rewrite − `lastturn`) nDCG@10, dense, paired, on turns > 1 (n = 495), for each
  rewriter. Prediction: Y(mixtral) **+0.08 (+0.04 to +0.12)**, Y(claude) +0.09 (+0.05 to +0.13), each CI above 0. On
  turn 1 the Mixtral rewrite equals `lastturn` on all 74 tasks, so its turn-1 Δ is exactly 0 by construction; pooled Δs
  are therefore about 495/569 of the later-turn Δ.
- **Pre-registered splits, reported, no claim beyond the CI:**
  - turn 1 vs turns > 1 (above);
  - Multi-Turn type on turns > 1: Follow-up (n = 420) vs Clarification (n = 75). Leaning: the rewrite gain is larger on
    Clarification (those turns lean hardest on context). n = 75 gives ±0.024 to ±0.045, so this is reported, not claimed.
    The released enrichments carry no standalone label, so T4's standalone split is not reproduced. The Claude rewrite's
    own `class` field is reported as an exploratory split (Claude-labelled, not human).
  - per domain (FiQA 180, Govt 201, Cloud 188): rewrite gain smallest on Cloud (T15 Elser: Cloud +0.01 vs FiQA +0.07,
    Govt +0.07).
- **FiQA anchor** (`mtrag/fiqa-doc`, n = 180): each arm's Δ vs `lastturn` has the same sign as on `mtrag/fiqa`
  (passage level); `lastturn` dense nDCG@10 below our BEIR-FiQA calibration 0.3687 (conversational turns, sparse
  passage-derived qrels).

**Harness checks, decided by construction (a failure means a broken harness, never a result):**
- H1: on the 74 turn-1 tasks, `lastturn`, `questions`, `history` and `rewrite-mixtral` are the same string (counted from
  the input files, 74 of 74). Their per-query scores must be **bit-identical** on those 74 for every retriever.
- H2 (falsifier, exploratory scratch run): `rewrite-claude` with every rewrite replaced by its `lastturn` text reproduces
  `lastturn-dense` on all 569 tasks.
- H3: every qrel target is in its domain's passage index (535 + 521 + 494 rows); passage ids do not collide across domains.

**Kill clause.** Δ(`rewrite-mixtral` − `lastturn`) nDCG@10 for **dense on turns > 1** has a CI upper bound below 0. MTRAG
T3 reports the opposite on every retriever, so that result means the loader or the qrels mapping is wrong. The post
then says so and makes no turn claim.

**Decider wiring (dense, nDCG@10).**
- (a) Which rewriter: Δ(`rewrite-claude` − `rewrite-mixtral`), pooled n = 569, CI excludes 0 (either sign) → flips to
  the better one; CI includes 0 → no difference shown, and the showcase may use the Claude route (the one we can run).
- (b) Whether a rewrite ships at all: for each rewriter, Δ(rewrite − `lastturn`) on turns > 1. A CI that includes 0
  (against T3/T4's direction) flips "ship a rewrite" for that rewriter. The decision reads (b) for the rewriter (a) picks.

**Power** (95% half-width lower bounds, from the NFCorpus PRF per-query Δ SD 0.104 and a pessimistic 0.20): n = 569
±0.009 to ±0.016; turns > 1 (495) ±0.009 to ±0.018; FiQA alone (180) ±0.015 to ±0.029; turn 1 (74) ±0.024 to ±0.046.
The turn-1 group is reported, not used for a claim except inside X.

**Held-out (optional, same lane, run last and only if time allows).** After the arms are frozen, run `lastturn`,
`questions`, `history` and `rewrite-claude` × dense / bm25 / rrf once on the released MTRAG-UN tasks with qrels (corpora
`mtragun/fiqa`, `mtragun/govt`, `mtragun/cloud`: 58 + 105 + 86 = 249; inputs from
`mtragun-human/generation_tasks/reference.jsonl`, `lastturn` = `|user|: ` + the last user turn, `questions` built as the
released MTRAG files are). MTRAG-UN releases **no rewrite file**, so the Claude-vs-Mixtral contrast cannot be held out.
Prediction: `rewrite-claude` − `lastturn` dense > 0 and `history` − `lastturn` < 0, same signs as on MTRAG. Never compared
with MTRAG-UN T2 (6 domains there, 4 released, 3 used).

## Mechanism

A follow-up turn ("Which is more important?") names nothing the index can match. Its referent is in the history. The
last turn alone therefore loses most on non-standalone turns. A rewrite puts the referent back while keeping the turn's
intent, which recovers part of the loss. Later turns also ask more specific questions with more relevant passages, so a
gap to turn 1 remains after the rewrite (T4). Concatenating the history puts the referent back too, but under a 256-piece
window it is dominated by the last agent answer. That answer was written from the previous turn's passages, so it drags
retrieval toward the passages already shown (§5.2). A stronger rewriter helps only where the weaker one fails to resolve
the reference. With a minimal-rewrite prompt and a decent baseline rewriter that set is small, so the Claude-vs-Mixtral
difference should be small.

## Not comparable

Our numbers never sit beside MTRAG T3/T4/T15 as "matches" or "beats": MiniLM-L6 at 256 word pieces vs BGE-base / Elser at
512, CLAPNQ left out, untuned BM25. Only the direction is compared.
