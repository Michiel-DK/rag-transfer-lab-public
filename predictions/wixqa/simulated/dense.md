# dense

Per-run gate file, WixQA-Simulated (pre-registered secondary set, reported separately, never pooled). The full prediction is `predictions/wixqa-baselines.md`, committed at 168833a before any run; this file copies the items that bear on this run.

## Prediction
Items 1–5 baseline and the kill clause: dense nDCG@10 between 0.25 and 0.55; kill if dense nDCG@10 < 0.10 or median judged@10 < 0.1.

## Mechanism
MiniLM-L6 over title + contents clipped at 256 tokens; support queries are short and product-worded.
