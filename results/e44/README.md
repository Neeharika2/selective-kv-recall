# E4.4 · Qwen3-4B selective recall

27 December 2026 · CUDA · FP16 · thinking disabled · 25 calibration histories · 100 synthetic questions · 700 responses

**Hybrid returned the requested value alone on 92 of 100 questions. Full history also scored 92/100.** The two methods succeeded on different questions. Hybrid gained four correct values and lost four relative to full history. Hybrid and forced selected identical chunks throughout and shared their decodes.

## Correct values and exact matches

Correct value means the output contains one distinct recognized value of the requested type matching the reference. It can miss ambiguity or negation. Exact match requires the normalized reference alone. Each split has 50 questions.

| Method | Original value | Fresh value | Original exact | Fresh exact | E4.3 → E4.4 fresh value |
|---|---:|---:|---:|---:|---:|
| No recall | 0% | 0% | 0% | 0% | 0% → 0% |
| M2 | 40% | 18% | 40% | 18% | 2% → 18% |
| Name | 100% | 18% | 40% | 0% | 12% → 18% |
| Name + field | 100% | 92% | 0% | 0% | 68% → 92% |
| Hybrid | 98% | 86% | 98% | 86% | 72% → 86% |
| Forced | 98% | 86% | 98% | 86% | 72% → 86% |
| Full history | 100% | 84% | 100% | 84% | 48% → 84% |

Compared with Qwen2.5-0.5B in E4.3, hybrid improved from 48 to 49 correct original answers and from 36 to 43 correct fresh answers. It gained 10 fresh answers and lost three. All 100 hybrid selections changed at least one chunk between models. Both covered the complete record every time. The comparison includes changes to model family, calibration, chat template and selected context. It cannot isolate parameter count.

## A difference in access to instructions

Only the first four tokens are permanently retained at the front of the history. These decode to the system header and “Read”. Chunk 0 contains “the project notes. Answer with the requested value only.” Hybrid kept this chunk 100/100 times and name + field kept it 0/100 times. Name alone achieved exact match on all 20 cases where it selected chunk 0 and none of the other 80. This association suggests a format confound. Chunk 0 also contains project text, and other selected chunks vary.

For Sage Lake Park, name + field returned “The badge color for Sage Lake Park is **ruby**.” Hybrid returned “ruby”. Both gave the correct value. For Sage Ridge Park, the question was “Give me the entry number for Sage Ridge Park.” Hybrid returned “1” despite selecting the complete record. Name + field and full history returned the correct value 5650.

Hybrid answered all 25 fresh colors and 18/25 fresh codes correctly. Six of its seven fresh misses used “entry number” (2/8 correct). The other miss used “PIN” (8/9 correct). Direct “access code” questions scored 8/8. Different projects and facts were used for each phrase.

## GPU measurements on fresh histories

| Metric | Hybrid | Full |
|---|---:|---:|
| Mean history KV visible to attention | 206.52 MiB | 1,457.52 MiB |
| Maximum PyTorch allocation during decode | 9,498.29 MiB | 11,226.17 MiB |
| Mean decode time | 308.93 ms | 955.90 ms |
| Mean generated tokens | 3.28 | 2.70 |

Hybrid exposed 85.83% less history KV to attention. Full KV remained allocated. No CPU offload or corresponding VRAM savings were demonstrated. Decode includes cache assembly and question processing. It excludes the shared 8,804.53 ms mean prefill and 131.73 ms mean selection phase, which builds and scores all indexes. The 3.09× decode time ratio is specific to this implementation. No matched timing exists for E4.3.

On fresh histories name + field averaged 858.52 packed index bytes. Hybrid added 42,172,416 bytes of M2 labels. The smaller index returned three more correct values on balance, with six gains and three losses, but had no exact matches.

## Recommended E4.5

Hold the same four selected chunks, question and model fixed. Give both selectors equal access to the complete system instruction by retaining its missing token positions, without duplicating them when chunk 0 is already present. Compare paired exact and value scores and account for the added tokens. Then test “entry number” versus “access code” on the same facts. Keep real GPU offload as a separate systems measurement.

## Verification

The archive passed CRC checks. Recomputed summary scores, paired IDs, token decoding, annotated coverage and visible KV sizes matched the saved results. The checker uses the Qwen3 tokenizer and the earlier E4.3 records.

[Paired answers](paired.csv) · [Summary](summary.csv) · [All responses](answers.csv) · [Archive](e44-results.zip)
