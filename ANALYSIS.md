# Research audit · 28 December 2026

**Keep the code. Restart the controlled evaluation at the first decision gate.** The original proposal asks whether a cheap estimate of attention on old chunks can decide when to transfer exact KV from CPU to GPU. We demonstrated a transfer prototype and found useful evidence about selection. We have yet to show that the automatic system delivers the proposed quality and cost trade-off.

## Check against the original protocol

The original protocol (not published) predates the measurements. The table uses the available pilots. The proposed 8B evaluation remains outstanding.

| Question | Evidence | Decision |
|---|---|---|
| H1 · Does the attention oracle stay within two points of full history? | E4.1 synthetic value rates were 12% at four chunks and 24% at eight vs 76% full. Strict exact match was zero throughout. LoCoMo exploratory F1 was 6.22 and 7.05 vs 7.82. | Adverse synthetic diagnostic. Original scoring was uninformative. No pass established. The 32-token chunk fallback is open. |
| H2 · Can cheap labels recover 50% of missing attention, double recency and reach rank correlation 0.60? | Calibrated M2 covered 18.85% on LoCoMo and 33.16% on synthetic. Recency ratios 7.04 and 19.33. Correlations 0.647 and 0.566. Even the best four by attention covered only 20.30% and 40.26%. | Failed the tested configuration. Changing a threshold cannot improve that coverage bound. |
| H3 · Halve recalls and transfer bytes within one point of always recalling | At 20%, calibrated M2 would trigger on 61% and 86% respectively. LoCoMo benefit AUC was 0.519. These are replays. | No qualifying operating point demonstrated. |
| H4 · Beat eviction at equal memory | No matched SnapKV or KVzip run. | Untested. |
| H5 · Low overhead | The early 0.299 ms timing covers the return copy alone. Later runs retained full KV. | End-to-end target untested. |
| H6 · Add two coverage points with landmarks | +0.47 LoCoMo and −2.51 synthetic vs calibrated mean. | Missed. Retain mean-only as a lower-cost control. |

G0 requires both H1 and H2. Keep the original targets visible. The system and benchmark gates G1 and G2 remain open.

## What the comparisons support

- E4.2 changed which KV chunks were visible at a fixed budget. For known evidence, 48/50 values were correct against 0/50 for M2 and the matched random replacement. This is evidence for selection as a bottleneck on this synthetic task. It gives no automatic retrieval score.
- E4.3 introduced a text index. It assumes three capitalized words, exact project names and a known field vocabulary. This is a change of method. Hybrid and forced returned identical chunk sets and shared decodes. Their agreement counts once.
- E4.4 M2 covered 25/100 complete records. It got all 25 right and 4/75 right otherwise. The [new BM25 check](results/bm25_coverage.csv) covered 64/100 compared with 100/100 for name + field. BM25 used the same removed 64-token chunks, four selections, lowercase alphanumeric words, k1 = 1.2, b = 0.75 and no expansion. This is post-hoc coverage only. Its memory cost and answer quality remain unknown.
- Hybrid and full each got 92/100 values. Four wins and four losses give a paired difference of 0 points with a 95% bootstrap interval of −6 to +6. A two-point equivalence claim is unsupported. Against name + field, hybrid gained three and lost seven, a difference of −4 points (−10 to +2, exact McNemar p = 0.344). The extra M2 labels cost about 40.22 MiB per fresh history. Their incremental factual benefit is unproven.
- The [paired analysis](results/paired_comparisons.csv) uses 10,000 question-level bootstrap draws with seed 0 and two-sided exact McNemar tests where pairs disagree. It is exploratory, with repeated templates, multiple comparisons and development reuse. It gives no population guarantee.

## Confounds that change the interpretation

1. Hybrid kept the instruction in chunk 0 on 100/100 examples. Name + field did so on 0/100. Exact match rewards format compliance. E4.5 holds other selected chunks fixed and adds 13 tokens to name + field. It also changes the context length slightly.
2. E4.3 to E4.4 changed architecture, model size, chat formatting, calibration and chunk choices. All 100 hybrid selections changed. The difference cannot be attributed to size alone.
3. “Fresh” reused seed 0, indices 50–99 with modified histories and prompts. These overlap the planned synthetic test pool. Treat both splits as development. The generator only has 650 ordered name pairs and uses four per index. Implement a larger disjoint pool before allocating new seeds.
4. The T4 prototype requires full prefill first. About 11.35 MiB of its allocation drop remains unexplained. E4.4's 85.83% reduction concerns visible KV alone. Its decode time excludes shared prefill and selection. No evidence yet supports a similar reduction in physical memory or user latency.

## Next decisions in order

1. Finish E4.5. Check baseline agreement and identical hybrid controls. Report exact match, value hits and paired losses. Preserve the system message for every selector in the next comparison.
2. Freeze a revised protocol before looking at new results. Check Qwen3 full-history performance on LoCoMo development questions with category-aware scoring and adequate answer lengths. Reserve unseen conversations, new facts and unseen paraphrases. Keep the original synthetic results as diagnostics.
3. Compare no recall, recent, seeded random, BM25, mean-only, M2, exact keys, name + field, hybrid, attention oracle, known evidence where available and full history. Freeze prompts, output caps and scoring. Compare both fixed four-chunk selection and matched total GPU bytes including metadata. Report CPU index cost separately. Test the smaller chunk fallback. Use paired intervals and cluster real questions by conversation.
4. Continue the attention route only if the gate criteria are met or a documented revision is justified. If text retrieval wins, evaluate text-guided KV reuse against fetching text and recomputing KV. If even known evidence fails, investigate context and position handling first.
5. Correct the threshold rule prospectively. For a trigger at score ≥ threshold, higher thresholds produce fewer recalls. Among development thresholds scoring at least always-recall minus one point, minimize actual transferred bytes and report the full curve. Freeze before held-out evaluation.
6. Once selection works, test real offload with the winning selector, matched eviction baselines, incremental updates and hardware measurements from the same runs. Include peak allocated and reserved memory, host bytes, both transfer directions, time to first token, total latency and output lengths. Keep the guide's decision and protocol changes in a dated amendment.
