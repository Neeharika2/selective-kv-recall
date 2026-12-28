# E3 · Comparing four-chunk selections

Run [E3.ipynb](kaggle/E3.ipynb) in Kaggle with Qwen2.5-0.5B-Instruct mounted as the only model. It contains the data generator, model code and summary. For the local CPU run use the parent project's Python requirements and a local copy of that model. From the project directory run

```bash
E3_MODEL=/path/to/Qwen2.5-0.5B-Instruct E3_OUT=results/e3 python e3/study.py
python e3/summary.py results/e3
python e3/verify.py
```

The verification script compares against the original CPU pilot predictions, so it expects CPU FP32 results and the original files under results/. It also checks that every question has outputs under all 11 conditions and that no selected set exceeds the full-attention top-four mass. Use a fresh output directory for other runs. E3_RESUME=1 resumes an interrupted run with the same code, weights and settings. E3_PREFIX optionally caches history tensors in a dedicated scratch directory. Never reuse this directory across models or precision settings.

## Design

- The original 10 questions repeat the old task with the exact history. The 100 new questions share a second synthetic history. The two tasks use separate prompt templates and have different lengths. Compare methods within each task.
- The second history contains 40 old facts and 30 recent facts. Twenty additional questions ask for one colour from each group in a specified order. Ten controls ask to repeat one colour from the prompt. The controls are easy by design. The 100 questions are correlated and reuse facts.
- The 64-token chunks start after four sink tokens. The visible history is fixed using the original four-vector budget. Keeping it fixed isolates the label choice. Bigger summaries increase total bytes, so this is not a matched-memory benchmark.
- M1 uses the key mean. M2 adds three largest-norm keys per head and layer. M3 adds seven. M4 adds three sampled without replacement, with torch seed 2026. M5 uses the M2 labels but averages scores over the tokens of the names in the question, or the requested word in copy controls. The generator supplies character spans for this diagnostic. M5 does not see answer locations.
- M6 compares resident-only queries to every offloaded key. The oracle uses queries that already saw the entire history. Both are expensive diagnostic references. Ranking by attention maximizes removed attention covered, not necessarily correct answers.
- For each layer, head and message token the scorer computes the visible attention denominator with a causal message mask. Each chunk uses the sum of the exponentiated scaled query/key products multiplied by 64 divided by the number of representative keys. Normalize against visible plus estimated offloaded mass, average, and take four chunks. M5 changes only the averaging positions.
- All selections are forced. There is no threshold or calibration. Each comparison uses the full reference cache in memory and selects exact KV tensors at their original absolute positions. No hardware performance claims follow. The same question and same set of chunks reuse one greedy decode. The answer limit is six tokens, excluding special tokens.
- Exact match uses lowercase answers with surrounding whitespace and final periods stripped. A two-colour answer requires both words in order. Evidence hit@4 counts the start of the old record for 60 questions. The stricter all_evidence_pct covers every chunk touched by that record. Mass coverage is computed against full attention. Label percentages exclude metadata and are relative to the full keys and values for the same chunk. M6's 50% denotes exact key storage.
