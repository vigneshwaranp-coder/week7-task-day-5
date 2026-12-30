# Experiment Log - Week 7 Day 5

| Experiment | Configuration | Local metrics | Observation / next action |
|---|---|---|---|
| Baseline | TF-IDF vector only, no reranker | Computed at notebook run | Establish reference hit@5 and latency. |
| Experiment 1 | BM25 + TF-IDF vectors with RRF | Computed at notebook run | Check whether lexical retrieval improves source hit rate. |
| Experiment 2 | Vector + reranker | Computed at notebook run | Compare ranking quality and latency. |
| Default decision | Selected automatically from the four measured configurations | See `retrieval_ablation_results.csv` and `experiment_log.json` | Highest Hit@5 first, then lowest mean latency. |

**Important:** Local deterministic proxy metrics are not official RAGAS judge scores. Hosted RAGAS is opt-in and can incur API charges. Add actual RAGAS scores and the before/after table after an approved judge run.
