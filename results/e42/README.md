# E4.2 · Can the model use a retrieved fact?

27 December 2026 · Qwen2.5-0.5B-Instruct · CUDA · 50 synthetic questions × 8 conditions

**Including the complete record in a four-chunk selection gave 48/50 correct values.** Calibrated M2 and the matched random control both scored 0/50. Selection is a major bottleneck on this development set. The forced condition used known locations. It measures what happens when the fact is supplied and cannot predict the performance of an automatic selector.

| Condition | Complete records | Codes | Colors | Correct values |
|---|---:|---:|---:|---:|
| No recall | 0 | 0/25 | 0/25 | 0/50 |
| M2, four or eight (each) | 0 | 0/25 | 0/25 | 0/50 |
| Random replacement, four or eight (each) | 0 | 0/25 | 0/25 | 0/50 |
| Forced, four | 50 | 25/25 | 23/25 | 48/50 (96%) |
| Forced, eight | 50 | 25/25 | 22/25 | 47/50 (94%) |
| Full history | 50 | 16/25 | 22/25 | 38/50 (76%) |

The random control removed the same M2 chunks as the forced intervention and inserted unrelated chunks. Each record spanned two chunks. The experiment does not establish whether both chunks were necessary. All 200 repeated baseline answers matched E4.1. No response reached 32 tokens. Strict value-only exact match was zero across all conditions. For every positive value score the first sentence explicitly gave the correct value for the requested project.

## Example and failures

“What is the badge color for Sage Lake Park?” The reference is ruby. M2 selected [0, 95, 114, 118] and answered jade. The control selected [0, 81, 95, 99] and answered jade. Forced recall selected [0, 21, 22, 95], including record chunks 21 and 22. The response was “The badge color for Sage Lake Park is ruby.”

Four-chunk forced recall corrected all 12 full-history errors but lost two answers that full history got right. Both forced budgets missed the colors for Sage Brook Park and Flint Sage Park. Eight chunks also missed Snow Fern Park. One question separates the budgets. These results do not establish that four chunks generally outperform eight.

## Next test

Keep the four-chunk budget. Compare M2 with a simple project-name lookup built from history text, retrieving adjacent chunks when a matching record crosses a boundary. Use only the question and history at retrieval time. Reserve record spans and answers for evaluation. Report index size, complete-record coverage and answer quality on fresh histories with similar names and paraphrased questions. Treat text lookup as a diagnostic baseline. This experiment measured neither transfer time nor GPU savings.

[Summary](summary.csv) · [All answers](answers.csv) · [Original archive](e42-results.zip)
