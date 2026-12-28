# E3.1 · Which questions benefit from retrieval?

We reconstructed the counts from the [accuracy table](accuracy.png), [per-history evidence hits](hits.png) and [Ben example](example.png). The [CSV](comparison.csv) contains the denominators in its column headings. Run `python3 check.py` to regenerate it from the transcribed percentages. The checks validate rounding and subgroup totals. The original per-question files were unavailable.

Qwen2.5-0.5B-Instruct answered 100 questions on each of three shuffled histories. The 300 questions include 120 old-only, 90 resident-only, 60 requiring both and 30 copy controls. The 180 questions requiring old information supply the evidence denominator. A hit means one of four selected chunks contained the start of the required old record. Retrieval was forced. The threshold and hardware savings were outside this test.

| Method | How chunks are ranked | Correct /300 | Old-only /120 | Evidence /180 |
|---|---|---:|---:|---:|
| M1 | Mean key, all message tokens | 98 | 19 | 17 |
| M2 | Mean plus three highest-norm keys, all tokens | 97 | 17 | 8 |
| M3 | Mean plus seven highest-norm keys | E3 only | — | — |
| M4 | Mean plus three randomly chosen keys | E3 only | — | — |
| M5 | M2 labels scored only at name tokens | 107 | 24 | 20 |
| M6 | All original keys queried with only resident context | 112 | 31 | 37 |
| M7 | Mean key scored at name tokens | 99 | 19 | 17 |
| M8 | Mean key scored at the last content token | 98 | 19 | 17 |
| M9 | M7 restricted to the middle third of layers | 99 | 20 | 17 |
| M10 | M7 using the quarter of heads most focused on a few chunks per layer | 105 | 22 | 18 |
| M11 | Cosine similarity of mean-pooled middle-layer question and chunk vectors | 97 | 18 | 12 |
| M12 | Equal-weight average of standardized M7 and M11 scores | 99 | 15 | 9 |
| Oracle | Full-history queries and exact keys | 151 | 65 | 92 |
| Recent | Four most recent removed chunks | 92 | 14 | 0 |
| Random | Four random removed chunks | 87 | 12 | 2 |
| Never | No retrieval | 92 | 14 | — |
| Full | All history | 141 | 55 | — |

## What changed

- Holding the labels fixed, M5 improved over M2 by ten correct answers and twelve evidence hits. Old-only questions accounted for seven of the ten additional correct answers. The template provides the name positions. Generalization to natural questions remains open.
- M10 needs one summary key per chunk, layer and KV head versus four for M5. The two-answer difference is too small to settle which method is preferable across new histories.
- M6 and the oracle both use exact keys. With resident-only queries M6 found 37 old records, versus 92 with full-history queries. This motivates checking how the query changes before further threshold tuning.
- The oracle hit 46/60, 12/60 and 34/60 old records by history. The large variation warrants a paired analysis of the same questions across shuffled assignments. M5 hit 7, 5 and 8 respectively.
- Even full history answered only 3/60 two-colour questions exactly, or 9/60 with punctuation ignored and word order retained. Check the prompting and generation limit separately before using this subset to judge retrieval.

## Worked example

In history 101, “What is Ben's secret color? Reply with one word.” had the answer **yellow** in chunk 0. M5 chose [0, 74, 1, 44] and M10 chose [0, 1, 3, 44]. Both answered yellow. No retrieval, recency and random retrieval answered blue. M2 also succeeded here, so this example illustrates retrieval without distinguishing the leading methods.
