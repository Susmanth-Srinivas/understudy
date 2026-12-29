# Understudy

A big LLM labels raw text. A small fine tuned model learns the same task and
replaces the big one at a fraction of the cost, but only if it matches the
big model on quality.

The example task is triage of public GitHub issues into type, priority and
component as structured JSON. Nothing in the pipeline is specific to issues:
any text plus a label schema would work.

## Status

| Phase | What | State |
| --- | --- | --- |
| 1 | Scope | done |
| 2 | Data pipeline and quality checks | in progress |
| 3 | Labeling with the big model, hand checked eval set | next |
| 4 | Fine tuning and model registry | |
| 5 | Eval gate and promotion rule | |
| 6 | Serving with shadow, canary and rollback | |
| 7 | Drift monitoring and retraining | |
| 8 | CI, results and demo | |
