# dense

Per-run gate file. The full prediction is `predictions/fiqa-baselines.md`, committed at 5f84ac8 before any run; this file copies the items that bear on this run.

## Prediction
Item 0 (calibration): NDCG@1000 0.467 and Recall@1000 0.908 (Bruch T2 Sem row), each within ±0.02. Kill clause: misses Bruch's Sem NDCG@1000 by more than 0.05 → the harness or loader is wrong for this corpus, no transfer claim.

## Mechanism
Same encoder (all-MiniLM-L6-v2), same 648 queries, same cutoff 1000 as Bruch T2; only the harness differs, so a match calibrates it.
