# E3.2 · Can a compact index match exact-key retrieval?

**No tested index below 10% matched M6’s 37 evidence hits.** M17 found the most evidence within the limit (26/180). M5 answered the most questions correctly within it (107/300). The difference between their answer counts was one question.

[Notebook screenshot](output.png) · [Verified aggregate counts](comparison.csv)

The screenshot supplied the aggregate tables. Counts for each question type and history were reconstructed from the rounded percentages. All 14 answer totals match the task breakdowns and the gains and losses against M6. Per-question files were unavailable. These are the same three synthetic histories as E3.1. All retrieval methods selected four chunks without a gate.

| Method | Index as % of removed FP16 KV | Evidence hits /180 | Old-only correct /120 | Total correct /300 |
|---|---:|---:|---:|---:|
| M2 · original labels | 3.125 | 8 | 17 | 97 |
| M5 · name-focused labels | 3.125 | 20 | 24 | 107 |
| M6 · exact keys | 50.00 | 37 | 31 | 112 |
| M13 · 8-bit keys | 25.78 | 37 | 27 | 106 |
| M14 · 4-bit keys | 13.28 | 31 | 26 | 106 |
| M15 · 12 coordinates | 9.38 | 20 | 23 | 105 |
| M16 · 9 selected KV heads | 9.38 | 11 | 14 | 99 |
| M17 · rerank eight candidates | 3.125 | 26 | 26 | 106 |
| M18 · 32 coordinates and 4-bit keys | 7.03 | 15 | 18 | 96 |
| Oracle · full-history queries | — | 92 | 65 | 151 |
| Full history | — | — | 55 | 141 |
| No recall | — | — | 14 | 92 |

## Where retrieval failed

M17 used M5 to shortlist eight chunks. Its 15% shortlist hit rate means 27 of 180 old facts reached reranking. Exact-key reranking kept 26 of those 27. The remaining 153 records were absent from the shortlist. Rechecking the eight candidates required 3 MiB of exact-key reads per question in the simulation. The 3.125% figure covers persistent index storage alone. This run cannot establish GPU memory or latency savings.

For “What is Ben's secret color?” the first history placed yellow in chunk 0. M17 chose [0, 1, 44, 74] and answered yellow. M15 chose [44, 16, 45, 47] and answered blue. M5 also answered yellow.

## Return to the proposal

Keep M2 as the original method, M5 as the lightweight alternative and M6 as a diagnostic. M13 matched M6's aggregate evidence count at a larger budget than allowed. M17 remains a secondary comparison because it reads old keys before the final four are selected. For E4, fit the original missing-attention estimator on reserved calibration data and check attention-mass recall, recency and correlation on held-out LoCoMo and custom development questions. The evidence-hit percentages above cannot substitute for attention-mass recall. Compare M5's name-focused ranking separately from the all-token gate.
