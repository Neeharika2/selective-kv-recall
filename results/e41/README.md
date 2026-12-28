# E4.1 · Recall audit · 27 December 2026

The Kaggle archive contains 50 synthetic questions and 100 LoCoMo development questions with 12 answer conditions each. The figures below use the per-question records and saved summaries. No GPU memory or transfer time was measured.

| Dataset and ranking | Missing attention captured by 4 | By 8 | Minimum fixed budget for 50% mean coverage |
|---|---:|---:|---:|
| Synthetic M2 calibrated | 33.16% | 40.45% | 14 |
| Synthetic M6 | 39.38% | 50.82% | 8 |
| Synthetic attention oracle | 40.26% | 51.17% | 8 |
| LoCoMo M2 calibrated | 18.85% | 22.78% | 53 |
| LoCoMo M6 | 19.66% | 24.33% | 47 |
| LoCoMo attention oracle | 20.30% | 25.11% | 45 |

Larger budgets were measured using attention curves only. The oracle maximizes attention coverage. It has no access to the correct answer for selection.

## Synthetic answers

All long-context methods scored zero on strict exact match at both limits. With full history the first eight tokens contained the correct unique value in 0/50 cases. At 32 tokens it appeared in 38/50, including 22/25 colors and 16/25 codes. This heuristic can misread negation. At eight chunks the same measure gave M2 calibrated 0/50, M6 8/50 and oracle 12/50. Their selections contained the start of the evidence record in 2, 12 and 23 cases respectively.

For “What is the badge color for Sage Lake Park?” the reference was “ruby”. Full history produced “the badge color for sage lake park is ruby”. The eight-chunk M2 calibrated answer ended in “silver” and the oracle answer in “crimson”.

## LoCoMo answers

Exploratory word F1 on a 0–100 scale was 4.16 without recall, 5.25 and 5.39 for forced calibrated M2 at four and eight chunks, and 7.82 with full history. The 20% gate triggered on 61/100 and scored 4.57 and 4.48 respectively. At eight chunks 88% of calibrated M2 answers reached the 20-token limit. Benefit AUC was 0.4815. These are development measurements on three conversations.

## Decision

Before tuning the gate, compare selection against a diagnostic that explicitly includes every chunk containing the gold record, holding the total budget fixed. This would separate failure to find the fact from failure to use it. Keep the original four-chunk target recorded.

[Custom summary](custom-summary.csv) · [LoCoMo summary](locomo-summary.csv)
