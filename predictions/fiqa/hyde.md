# hyde

Per-run gate file. The full prediction is `predictions/fiqa-hyde.md`, committed in the same commit ("predictions: fiqa-hyde") before any generation call; this file copies the items that bear on this run and fixes how two of them are counted.

## Prediction
`dense-hyde` (HyDE Eq. 8, N = 1: normalise((f(q) + f(p)) / 2), MiniLM-L6, one Haiku 5.5 passage per query from `results/fiqa/rewrite/generations.json`, sha256-pinned) vs `dense` on all 648: Δ nDCG@10 point +0.025, range −0.005 to +0.050, "holds" = CI lower bound above 0; Δ recall@50 point +0.020, range −0.010 to +0.050. On the seeded 200: below `rerank-llm` by more than 0.06 nDCG@10, CI below 0. Kill clause: Δ nDCG@10 CI upper bound below 0. Decider flip: the CI includes 0 or sits below it.

Counting rules, fixed here before any call (applied by the lane's analysis script, no judgement):
- **null generation**: the stored entry is `None` (every attempt failed or came back empty).
- **non-passage**: a non-null passage that (a) has fewer than 20 words, or (b) starts (case-insensitive) with "I'm sorry", "I am sorry", "I can't", "I cannot", "I'm unable", "I am unable", "Could you", "Can you clarify", "Please provide" or "Please clarify", or (c) whose last character is "?". Prediction: at most 5 of 648.
- **over length**: more than 100 whitespace-separated words. Reported, not a failure (the NFCorpus lane had 137 of 323).
- Thinking: reported as the sum of per-call `thinking_tokens`; "thinking off" only if that sum is 0.

## Mechanism
An answer-shaped passage shares vocabulary with the accepted answer posts that a short question lacks; averaging its vector with the query's pulls the query toward the answer region. FiQA's labels are answer posts no public page lists under the question, so the NFCorpus source-recall route is closed here. MiniLM-L6 is weaker than Contriever's HyDE setting, so the gain stays under the paper's FiQA +2.8 points.
