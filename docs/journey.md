# Selective KV recall • Research journey
**26 December 2026 | Qwen2.5-0.5B-Instruct | CPU and NVIDIA Tesla T4**

On the T4, we moved 69 chunks from GPU memory to CPU RAM. Forcing the model to fetch four chunks brought back Ada’s answer. The automatic rule skipped every question, so it missed that opportunity.

## Execution timeline

The rows follow the experiment sequence. The GPU screenshot contains no execution timestamp.

| Stage | What we ran | Result | What we tested next |
|---|---|---|---|
| 01 · CPU simulation | Hid 69 chunks and used full attention to choose four to restore | 7/10 correct with those four, 1/10 without recall | Can compact summaries choose the chunks? |
| 02 · CPU label test | Ranked chunks from summaries on the same ten colour questions | 3/10 with forced recall, 1/10 with automatic recall | Does the method work on conversation questions? |
| 03 · CPU conversation test | Asked ten LoCoMo questions about one conversation | 2.53% word-overlap F1 with forced recall, 3.78% without | Why did the rule skip all 20 CPU questions? |
| 04 · CPU diagnostic | Compared estimated attention with full attention on the colour task | 6.40% estimated versus 19.82% measured on average | Can the prototype physically move and restore the cache? |
| 05 · T4 hardware test | Offloaded old chunks and repeated the ten colour questions | 2/10 with forced recall, 1/10 with automatic recall. A 3 MiB return copy averaged 0.299 ms. | Test whether rankings change with the question and validate memory accounting. |
| 06 · E3 CPU | Compared six scoring methods and five references on 10 pilot and 100 mixed questions | Mean-only and name-focused scoring tied at 43/100 | Check reproducibility on CUDA |
| 07 · E3 CUDA | Repeated both histories with the same four-chunk limit | Mean-only 43/100, name-focused 42/100, original 40/100 | Compare selection on fresh histories and repair two-colour scoring |
| 08 · E3.1 | Compared 15 conditions across three shuffled histories | M5 scored 107/300 and found 20/180 old records. M10 scored 105/300 with one summary key instead of four. | Inspect query changes across histories and validate two-colour answers |
| 09 · E3.2 | Compared compact indexes with M6 on the same 300 questions | M17 found 26/180 old records versus M6’s 37. M5 scored 107/300, M17 scored 106/300. | Return to calibration and the original pilot criteria |
| 10 · E4 | Calibrated M2 on separate histories and replayed a 20% gate | Mean absolute error fell from 10.35 to 6.92 points on LoCoMo and 14.57 to 4.07 on synthetic histories. Four chunks recovered 18.85% and 33.16% of missing attention. | Check answer length and scoring before tuning the gate |
| 11 · E4.1 | Compared 8 and 32 response tokens, and 4 and 8 chunks | Full history contained the correct synthetic value in 38/50 answers at 32 tokens. Calibrated M2 recovered 0/50 at eight chunks. | Test selection with the known evidence included |
| 12 · E4.2 | Forced the known record into fixed budgets and checked matched random replacements | Correct values were 48/50 at four chunks and 47/50 at eight. M2 and controls scored zero. Full history scored 38/50. | Test automatic selection using the project name without known locations |
| 13 · E4.3 selection check | Indexed project names and requested fields, with four chunks per query | Complete fresh records found in 5/50 by name and 50/50 by name plus field. Original hybrid matched all 50 forced sets. | [Measure answer quality on GPU](../results/e43/selection-check.md) |
| 14 · E4.3 GPU | Compared seven conditions on two sets of 50 synthetic questions | Hybrid covered every record and returned correct values on 48/50 original and 36/50 fresh questions. Name + field scored 49/50 and 34/50. | Test paired wording changes with the same chunks |
| 15 · E4.4 | Ran seven methods with Qwen3-4B and recalibrated M2 | Hybrid and full history each scored 92/100 exact. Name + field returned 96/100 correct values and zero exact matches. | Equalize access to the system instruction |

## E4.4 example and decision

On 27 December Qwen3-4B returned “ruby” with hybrid recall and a complete sentence containing ruby with name + field. Only hybrid kept chunk 0 in this comparison. That chunk contains the value-only instruction. On fresh questions hybrid improved from 72% to 86% correct values across model families. The full cache stayed on the GPU. [E4.4 measurements and paired results](../results/e44/README.md).

## E4.3 example and decision

On 27 December automatic hybrid recall reproduced the original forced result for Sage Lake Park, answering ruby. For Sage Ridge Park it retrieved both record chunks but gave 10 for “entry number” when the stored access code was 5650. Test wording while keeping the facts and selections fixed. [E4.3 results and limitations](../results/e43/README.md).

## E4.2 example and decision

On 27 December M2 answered jade for Sage Lake Park. Replacing two chunks with the record in chunks 21 and 22 changed the answer to ruby. Random replacement still gave jade. This isolates selection as a major bottleneck in these synthetic histories. Strict value-only exact match stayed zero. [E4.2 findings and paired comparison](../results/e42/README.md).

## E4.1 example and decision

On 27 December the full-history answer for Sage Lake Park ended in “ruby”. With eight chunks M2 answered “silver” and the attention oracle answered “crimson”. Calibrated M2 required 14 synthetic chunks and 53 LoCoMo chunks for 50% mean attention coverage. [See E4.1 results](../results/e41/README.md).

## E4 example and decision

Reviewed 27 December 2026. For “What is the badge color for Sage Lake Park?” calibration raised the estimate from 10.83% to 21.73%, crossing the 20% threshold. The true share was 24.87%. The GPU full-cache answer ended at “the badge color for sage lake park is”. A separate 32-token CPU replay completed the sentence with “ruby”. The one-word scoring rule would still reject the sentence.

Even the best four chunks captured only 20.30% on LoCoMo and 40.26% on synthetic histories. The original 50% target was unreachable here. [E4 results, examples and next checks](../results/e4/README.md)

## E3.2 example and decision

Ben’s colour was yellow in chunk 0. M17 restored that chunk and answered yellow. M15 missed it and answered blue. Across all questions requiring older facts, M17’s eight-candidate shortlist found 27 of 180 records. Reranking retained 26. No index under 10% matched exact-key evidence retrieval. The experiment forced retrieval and measured representation size. Whether the automatic gate can reduce transfers while preserving accuracy remains open.

[Comparison and next experiment](../results/e32/README.md) · [Results CSV](../results/e32/comparison.csv) · [Kaggle output](../results/e32/output.png)

## E3.1 example and decision

For “What is Ben's secret color?” in the first history, both M5 and M10 selected chunk 0 and answered yellow. Without retrieval the answer was blue. Across all histories M5 improved on M2 by ten correct answers. It still missed 160 of 180 old records. Compare M5 and M10 on old-only questions before deciding which to use for threshold tuning.

[Methods and interpretation](../results/e31/README.md) · [E3.1 counts](../results/e31/comparison.csv) · [Example output](../results/e31/example.png)

## E3 follow-up

All nine retrieval methods matched their CPU evidence-hit counts on the 60 mixed questions requiring old facts. Mean-only scoring chose a single set of four chunks. Name-focused scoring chose 32 sets but found the evidence just 6 times. Exact keys with resident queries found 13 records, versus 43 with full-history queries. E3 forced selection and kept the full reference history for diagnostics. It did not measure automatic triggers or transfer speed.

[CUDA table](../results/e3/cuda-output.png) · [CUDA metrics](../results/e3/cuda-comparison.csv) · [CPU metrics](../results/e3/comparison.csv)

## Example inputs and outputs

The history contained “Ada's secret color is red.” and “Eli's secret color is purple.” Each question ended with “Reply with one word.” The table shows the model’s answers after the script converted them to lowercase and removed final periods.

| Input | Expected | CPU oracle | CPU forced | T4 without recall | T4 automatic | T4 forced |
|---|---|---|---|---|---|---|
| What is Ada's secret color? | red | red | red | blue | blue | **red** |
| What is Eli's secret color? | purple | purple | purple | blue | blue | **blue** |

**Ada’s execution on the T4.** The probe estimated that 6.34% of attention would go to removed history. The 20% rule skipped retrieval, and the model answered `blue`. In a separate comparison, we forced retrieval of chunks 0, 1, 5 and 67. Chunk 0 contained Ada’s fact. The model answered `red`.

**Eli’s execution on the T4.** The same four chunks omitted chunk 21, where Eli’s fact began. The model answered `blue` even after the transfer. The CPU label run had selected 0, 1, 5 and 21 and answered `purple`. These examples separate two problems. The rule can skip useful information, and the ranking can miss the information even when retrieval runs.

**LoCoMo example.** We asked “What did Gina design for her store?” The reference was “the space, furniture, and decor”. With forced recall the answer began “based on the conversation, gina designed a new website for her store.” The response missed the requested details.

## 1. Would retrieving old information help?

We hid ten name–colour facts among 320 library log entries. Each question used the same 5,741-token history. We knew where each fact was, so we could test retrieval before building a way to find it automatically. The first pilot simulated removal by excluding 69 old chunks from the active cache while keeping the original available.

| What the model could see | Correct answers out of 10 |
|---|---:|
| Entire history | 6 |
| Old chunks removed | 1 |
| Four most recent removed chunks restored | 1 |
| Four random chunks restored | 4 |
| Four chunks chosen using full attention (oracle) | 7 |
| One chunk known to contain the start of the fact | 9 |

**Decision.** Recency alone missed the older facts. The oracle found the evidence start for 8 of 10 questions, but it needed access to the full history. We tried a smaller index that could rank chunks without reading all the old keys. The 9/10 result uses known answer locations. It is a diagnostic, and ten questions cannot establish superiority over full attention.

## 2. Could we find the right chunks cheaply?

We used PyTorch and Hugging Face Transformers to read each layer’s keys and values from DynamicCache. We processed the history in 256-token batches and divided older memory into 64-token chunks. We kept the first four tokens, the latest 256, partial chunks and additional chunks that fit the budget.

For each complete chunk, layer and key/value head, we kept four key vectors as a summary — the mean and the three largest by length. We stored older complete keys and values separately. A first pass over the question captured its query vectors. Comparing them with the summaries gave us a ranking and an estimate of the attention going to removed history.

We compared always fetching the top four with fetching only when the estimate reached 20%. On a fetch we restored the chunks in order and reran the question at its original positions. Otherwise we continued from the first pass.

| Strategy | Synthetic, 10 questions | LoCoMo, 10 questions |
|---|---:|---:|
| Never fetch | 10% | 3.78% |
| Always fetch our top four | 30% | 2.53% |
| Let the 20% threshold decide | 10% | 3.78% |
| Full history | 60% | Unmeasured |

Scores are mean word-overlap F1. On the one-word colour task they match exact accuracy. LoCoMo used one text-only development conversation with 11,411 tokens and 160 removed chunks. These are preliminary diagnostics using our own scoring. Each question starts from a fixed history.

**What failed.** Always fetching recovered Ada and Eli, but still missed seven answers. Eight questions produced exactly the same four chunk IDs (0, 1, 5, 37). On LoCoMo, always fetching lowered F1 by 1.25 percentage points. This makes question-specific ranking a priority.

## 3. Why did the automatic decision fail?

**The gate skipped all 20 CPU questions.** Estimates ranged from 6.25% to 6.58% on the colour task and 13.07% to 15.53% on LoCoMo. Neither range reached the trial threshold.

We reran full attention separately on the colour task to check what the summaries missed.

| Diagnostic | Finding |
|---|---|
| Mean estimated share of attention going to removed history | 6.40% |
| Mean measured share with full history | 19.82% |
| Rank correlation between estimates and measurements | −0.03 |
| Share of removed attention covered by four recent chunks | 2.88% |
| Share covered by our four selected chunks | 39.98% |
| Share covered by the best four under full attention | 48.04% |

**Lesson.** Our selections covered substantially more attention than recent chunks, yet still missed answers. Attention coverage and factual recall measure different things. The estimates were low and barely tracked differences between questions. Even the mean measured share was below 20%.

We replayed saved answers at other thresholds. Around 6.27%, nine synthetic questions would trigger and F1 would reach 30%, matching always fetching. This replay measures neither transfer time nor performance on unseen questions. Lowering a threshold alone cannot improve chunk rankings.

## 4. What happened on the GPU?

We ran the same 5,741-token synthetic history on one Kaggle Tesla T4 using FP16. The script built the full cache, created labels, copied older keys and values into pinned CPU RAM, compacted the GPU cache and released the original cache. We then ran automatic, never-recall and always-recall comparisons. Each question started from the same history.

| Measurement | T4 result | What it covers |
|---|---:|---|
| Old cache copied to CPU | 69 chunks · 51.75 MiB | 64 tokens per chunk |
| Labels retained on GPU | 1.99 MiB | Mean and three landmark keys for each of 85 chunks |
| Net drop in GPU memory allocated by PyTorch | 61.10 MiB | Difference between the two allocation readings |
| Offloading and compaction | 195.06 ms | Includes label creation, copies and cache reorganisation |
| Automatic recalls | 0/10 | Zero bytes returned to the GPU on the automatic path |
| Forced recall per question | 4 chunks · 3 MiB | One batch from CPU to GPU |
| Mean CPU-to-GPU copy time | 0.299 ms | Ten forced copies. Excludes ranking, host preparation, rerunning the question and decoding. |

**Memory check.** Allocated GPU memory fell from 1,088,390,656 to 1,024,319,488 bytes. The old KV tensors occupied 51.75 MiB and the labels took 1.99 MiB, implying a 49.76 MiB reduction from those tensors alone. The remaining 11.35 MiB of the observed drop is unexplained. We need a breakdown of live allocations before attributing the full drop to KV offloading. The initial full cache still determines whether the history fits during setup.

| T4 strategy | Correct answers | Accuracy |
|---|---:|---:|
| Never recall | 1/10 | 10% |
| Automatic recall at 20% | 1/10 | 10% |
| Always restore the four selected chunks | 2/10 | 20% |

All ten T4 questions returned the same four chunk IDs. The CPU and T4 forced-recall scores differ by one answer. Precision and execution environment also differed, so this sample cannot isolate the cause.

## 5. What we can report

The hardware test confirms that the prototype can move old KV chunks into CPU RAM and retrieve selected chunks on a T4. The automatic rule has yet to demonstrate an accuracy gain. Three CPU tests passed for cache reconstruction, attention arithmetic and both trigger branches.

**Next experiments.** Fit the correction factors on reserved calibration conversations and evaluate them on separate development data. Investigate repeated rankings. Repeat GPU measurements with comparison passes disabled, measuring peak allocation and time to first token. Continuous conversation updates remain future work.

## Evidence saved with this record

[First pilot](../results/summary.txt) · [CPU label summary](../results/phase2-summary.txt) · [Per-question attention and answers](../results/recall.oracle.json) · [Threshold replay](../results/recall.oracle.curve.json) · [Test output](pilot-tests.txt) · [T4 notebook screenshot](../results/t4-notebook-output.png)

The GPU figures and example outputs were transcribed from the supplied screenshot. The original CPU logs, predictions and threshold curves are preserved. The GPU run’s raw JSON was unavailable.
