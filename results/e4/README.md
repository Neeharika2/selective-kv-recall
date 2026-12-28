# E4 results · Missing attention and selective recall

Reviewed 27 December 2026. Qwen2.5-0.5B-Instruct, Kaggle CUDA. The executed notebook matches the local E4 source. [Comparison](comparison.csv) and [criteria](criteria.csv) preserve the displayed precision. Plots for [LoCoMo](locomo.png) and [synthetic histories](custom.png) come from the saved outputs. The per-question ZIP was unavailable locally.

## What changed

M2 represents each old chunk with its average key and three high-norm keys for each layer and KV head. Calibration learns a correction factor from separate histories without using answers. We fitted on 435 LoCoMo questions and 25 synthetic histories, then evaluated 100 questions from three other LoCoMo conversations and 50 new synthetic histories. These are development results.

Missing attention is the fraction of full-context attention assigned to chunks outside the active cache. The gate asks how much attention is missing. Ranking asks which four chunks would recover the largest share of it. Neither measure directly tells us if the answer will improve.

| Measure | LoCoMo | Synthetic |
|---|---:|---:|
| Actual mean missing share | 27.34% | 24.76% |
| Mean estimate before → after calibration | 17.00% → 20.42% | 10.19% → 20.69% |
| Mean absolute error in percentage points | 10.35 → 6.92 | 14.57 → 4.07 |
| Questions that would trigger at 20% | 6 → 61 of 100 | 0 → 43 of 50 |
| Spearman correlation | 0.6563 → 0.6472 | 0.5895 → 0.5657 |
| Missing attention captured by four chunks | 19.25% → 18.85% | 33.91% → 33.16% |
| Calibrated coverage relative to four most recent chunks | 7.04× | 19.33× |
| Best four chunks by true attention (oracle) | 20.30% | 40.26% |

The 20% gate was replayed from scores. E4 kept full KV available for reference and forced recall for answer comparisons. It gives no new transfer timing or memory savings.

## Decision

H2 failed on both datasets. Both beat twice the recent baseline. Only LoCoMo met the 0.60 correlation target. Neither met 50% coverage. Even the best possible four chunks by attention fell short. For the same chunks and questions, the next four can carry at most as much attention as the first four. Thus even eight chunks on LoCoMo can cover at most about 40.6% on average. This bound concerns attention coverage only. It does not bound answer accuracy or apply to a different chunk size.

H6 also missed its two-point target. Adding landmarks to the calibrated mean changed coverage by +0.47 points on LoCoMo and −2.51 points on synthetic histories. Keep the original targets recorded and defer E5 threshold tuning.

LoCoMo forced calibrated M2 improved word-overlap F1 on 19 questions, hurt 9 and tied on 72 versus no recall. Mean F1 was 0.0525, compared with 0.0533 before calibration, 0.0416 without recall and 0.0782 with full history. These are exploratory scores. Benefit AUC fell from 0.5886 to 0.5192, close to chance. For “How did Gina promote her clothes store?” the estimate rose from 14.73% to 17.61% against 24.18% actual. A 20% gate would still skip it, although forced recall raised F1 from 0.2041 to 0.28.

## Why the synthetic scores need checking

All 50 short-context checks passed. All evaluated long-context answer methods scored 0/50 exact matches, including full history. For “What is the badge color for Sage Lake Park?” the reference was “ruby”. M2 rose from 10.83% to 21.73% against 24.87% actual, changing the simulated decision from skip to recall. The GPU full-cache output ended at “the badge color for sage lake park is” after eight tokens.

A [separate CPU replay](replay.log) with 9,741 history tokens and a 32-token limit returned “the badge color for sage lake park is ruby”. This includes the correct fact and still fails strict one-word matching. Hardware, precision and library versions differed. One example cannot establish how many of the other answers were cut short.

## E4.1 measurement check

1. Run `python e4/audit.py /path/to/e4-results.zip` from the project root to read the original Kaggle JSON, compare four and eight chunks and replay the 20% rule without GPU computation. Eight-chunk answer quality was never measured. The audit script was tested on a fixture only.
2. Repeat the same 50 synthetic questions with full history first, keeping the prompt fixed and raising the limit to 32. Record complete answers and termination reasons. Keep strict exact match and report a separate check for a single unambiguous correct value. In the diagnostic copy select the metric by dataset ID because the original scorer switches to F1 when the limit changes.
3. Compare no recall, M2 and oracle under the same scoring conditions. Keep answer benefit and attention coverage separate. Changing the threshold alone cannot fix the four-chunk coverage limit.
