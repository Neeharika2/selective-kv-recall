# E3 · Chunk selection results

**26 December 2026 · Qwen2.5-0.5B-Instruct · CPU and CUDA**

## CUDA repeat compared with CPU

[CUDA output screenshot](cuda-output.png) · [CUDA metrics](cuda-comparison.csv) · [CPU metrics](comparison.csv)

The notebook completed both histories on CUDA with PyTorch 2.11.0+cu130 and Transformers 5.20.2. The local run used PyTorch 2.8.0+cpu and Transformers 4.57.3. The code uses FP16 on CUDA and FP32 on CPU. These are repeat measurements of the same questions. Differences cannot be attributed to hardware alone.

| Method | CPU correct /100 | CUDA correct /100 | CUDA old-only /40 | Evidence hits /60 on both | CUDA distinct sets |
|---|---:|---:|---:|---:|---:|
| M1 · mean | 43 | 43 | 9 | 5 | 1 |
| M2 · original | 41 | 40 | 6 | 3 | 1 |
| M3 · seven high-norm keys | 37 | 37 | 3 | 2 | 3 |
| M4 · three random keys | 41 | 41 | 8 | 6 | 3 |
| M5 · name-focused | 43 | 42 | 9 | 6 | 32 |
| M6 · exact keys | 47 | 47 | 13 | 13 | 6 |
| Full-attention oracle | 64 | 64 | 29 | 43 | 26 |
| Recent | 31 | 31 | 3 | 0 | 1 |
| Random chunks | 29 | 29 | 1 | 2 | 100 |
| Never recall | 31 | 31 | 3 | — | — |
| Full history | 55 | 55 | 22 | — | — |

**Interpretation.** M1 and M5 tied on old-only and recent-only questions. M1’s one-answer advantage came from the copy controls. It selected the same four chunks on every question. M5 varied its selection but still missed 54 of 60 old records. On the original ten questions M2 scored 2/10 on CUDA and 3/10 on CPU. The other ten conditions matched in aggregate accuracy.

**Scoring limitation.** Every CUDA condition scored 0/20 on two-colour prompts, including full history. Inspect output formatting and the six-token cap before drawing conclusions from that subset. The punctuation check below uses CPU responses only.

The CUDA CSV transcribes the supplied tables and printed metrics. Blank cells indicate unavailable or inapplicable metrics. Subgroup totals, evidence counts and weighted attention coverage agree with the reported aggregates. The interactive viewer and per-question JSON files below contain CPU answers only.

## Original CPU comparison

The mean key alone matched the best compact method at 43/100 with a quarter of the original label storage. Neither method retrieved the old evidence reliably. The ten pilot questions and the 100 new questions use different histories. Each column compares methods on the same history.

[Explore every question](comparison.html) · [Metrics by group](comparison.csv) · [Checks](verification.txt)

| Method | Pilot correct /10 | New correct /100 | Old evidence hits /60 | Removed attention covered | Key bytes as % of chunk KV |
|---|---:|---:|---:|---:|---:|
| M1 · mean only | 3 | 43 | 5 | 44.72% | 0.78% |
| M2 · mean + 3 highest-norm keys | 3 | 41 | 3 | 41.33% | 3.13% |
| M3 · mean + 7 highest-norm keys | 2 | 37 | 2 | 40.89% | 6.25% |
| M4 · mean + 3 random keys | 4 | 41 | 6 | 44.22% | 3.13% |
| M5 · M2 scored at name tokens | 4 | 43 | 6 | 41.30% | 3.13% |
| M6 · all keys, resident queries | 5 | 47 | 13 | 45.44% | 50% |
| Full-attention oracle | 7 | 64 | 43 | 45.60% | Full access |
| Four most recent chunks | 1 | 31 | 0 | 3.02% | — |
| Four random chunks | 4 | 29 | 2 | 3.78% | — |
| No recall | 1 | 31 | — | — | — |
| Full history | 6 | 55 | — | — | — |

## What changed on CPU

1. **Ranking.** M2 selected 0, 74, 44 and 75 for every new question. M5 selected 30 distinct sets. It gained six correct answers and lost four relative to M2. One synthetic history and one random seed provide little evidence for a two-answer advantage.
2. **Example.** For “What is Fay's secret color?” the new history says green in chunk 7. M2 answered yellow. M5 chose 0, 7, 74 and 65 and answered green. The oracle also found chunk 7 but answered black. Finding the record does not guarantee using it correctly.
3. **Attention versus evidence.** M6 and the oracle covered almost identical attention mass, yet hit 13 versus 43 old records. They use the same exact keys. The difference is whether the model saw the full history while constructing its query vectors. Probe quality deserves a separate test before tuning a threshold.
4. **Question mix.** Of M5's 43 correct answers, 9 came from 40 old-only questions, 25 from 30 recent-only questions and 9 from 10 copy controls. All methods scored zero strict matches on the 20 two-colour prompts. Some answered with commas or names, and generation stopped after six tokens. Ignoring punctuation while requiring exactly two words in order gives 4/20 for full history and the oracle, 2/20 for M6 and 0/20 for M1, M2 and M5. This secondary diagnostic leaves the original scores unchanged.

## Decision

Keep M1 as the low-cost baseline. Next compare M1 and M2 summaries crossed with all-token and name-only scoring on fresh histories and seeds. Use a consistent two-colour format and a longer generation limit. Verify evidence hits on old-only questions before selecting a threshold.

All four-chunk runs forced retrieval. Each shared the same resident tokens. Storage percentages describe labels relative to original chunk KV, not measured memory savings. E3 retains the full history for reference calculations. The measurements do not describe GPU speed, automatic triggers or a general conversational benchmark.
