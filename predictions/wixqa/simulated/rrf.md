# rrf

Per-run gate file, WixQA-Simulated (pre-registered secondary set, reported separately, never pooled). The full prediction is `predictions/wixqa-baselines.md`, committed at 168833a before any run; this file copies the items that bear on this run.

## Prediction
Item 2: Δ(rrf − dense) nDCG@10 CI straddles 0, point +0.01; a CI above 0 is how it fails.

## Mechanism
Rank averaging hands back roughly the stronger parent; if BM25 is closer to dense here, RRF has more to add.
