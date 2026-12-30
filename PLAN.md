# Next stages

1. Validation is fixed at 300 questions across 15 Spider training databases. Keep all three development stages database-disjoint and both tests sealed. See the [selection rule](README.md#reproducible-selection) and [Mac baselines](RESULTS.md). Keep the first SFT run at one epoch of rank-16 attention-only LoRA (alpha 32, learning rate 2e-4, effective batch 8).
2. After explicit rental approval, run the [combined job](cloud/README.md). Check timing.json and stats.json, then compare the three Transformer validation runs. Review joins and schema grounding. Only compare scores within one engine and precision.
3. Budget separately for the ten-step GRPO pilot. Inspect the screening yield, sample SQL, reward distribution, KL, validity and length. Authorize a longer run separately if justified. Evaluate the stacked SFT and GRPO deltas alongside the original baselines.
4. Lock all choices before final evaluation. Extend paired GPU evaluation to both frozen test sets and report paired accuracy differences, clustered uncertainty, GPU hours and memory. Build FastAPI and static replay, add model and data cards, then publish the portfolio entry.
