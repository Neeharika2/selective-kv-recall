# E4 · Can we estimate how much attention is missing?

Select **GPU T4 x2** and choose **Run All**. This notebook uses one GPU and the attached Qwen2.5-0.5B-Instruct model. Internet is unnecessary. Each dataset produces a checkpoint. Download **e4-results.zip** from Output after the final cell.

The main comparison is **M2_raw versus M2_cal**. The desired changes are lower absolute error, stronger correlation with full-history attention and better retrieval of the missing mass. The 20% trigger rate is a diagnostic replay. No threshold is tuned here.

| Dataset | Fit | Evaluate |
|---|---|---|
| LoCoMo | 435 questions across conv-48 and conv-49 | 100 category-stratified questions from conv-30, conv-44 and conv-42 |
| Synthetic returning topics | 25 histories, seed 1 | 50 new histories, seed 0 |

The private notebook includes a compressed text-only subset of [LoCoMo](https://github.com/snap-research/locomo/blob/main/data/locomo10.json). Calibration uses no answers. No test conversations are included. The seed-0 shuffled split follows the previous pilot. Keep this notebook private. For the custom task the model must recall one of two early project facts after at least half the conversation has passed. Later projects share similar names and codes.

## What is measured

- **M1** stores the mean key. **M2** adds three high-norm keys per layer and KV head. Fit one factor per layer and KV head separately for each dataset and representation. The numerator sums exact unnormalized offloaded attention using resident queries. The denominator sums its label approximation. Use log space for both sums. Freeze before evaluation.
- **M5** changes only M2 ranking by scoring capitalized name-like words after the first word, with an all-token fallback. Its gate uses M2's estimate. **M6** uses exact keys and resident queries. **Oracle** uses exact keys and full-history queries. These isolate label and query error.
- **Mass@4** is the share of actual missing attention captured by four retrieved chunks. Spearman measures whether the estimates order questions correctly. MAE is the average absolute difference from the actual missing share. The H2 screen requires mass@4 ≥ 50%, at least twice recency and Spearman ≥ 0.60 on each dataset. Compare calibrated M2 and M1 for the two-point landmark improvement target.
- **Benefit AUC** asks whether higher scores predict a better answer after forced recall than after no recall. A value near 0.5 indicates little separation. An empty AUC means only one class occurred. Repeated questions from a single history are correlated.
- **Quality** is exact match on synthetic questions and exploratory word-overlap F1 for LoCoMo with unknown as the adversarial reference. These are pilot prompts and scoring, not the official benchmark evaluator. Each dataset has its own score. The original test split stays untouched.
- **Limits.** Full KV stays available for reference scoring. No GPU savings or transfer timings are inferred. M17 is excluded because its first stage must read original keys before reranking. This small-model diagnostic alone cannot pass the full protocol. The custom data include a short-context answer check, and all examples remain logged. The filtered table is a sensitivity analysis. Human review of generated histories is pending.
