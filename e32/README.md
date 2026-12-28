# E3.2 · Can a small index match exact-key retrieval?
With **GPU T4 x2** selected, click **Run All**. One GPU is used. The attached Qwen2.5-0.5B-Instruct model runs offline. Download **e32-results.zip** from Output after completion.

This notebook reuses the E3.1 tasks and the same seeds 101, 202 and 303. Each history has 40 old-only, 30 recent-only, 20 two-colour and 10 copy questions. They are correlated synthetic examples. This is a paired comparison on development data.

**Primary comparison.** Among selectors using less than 10% of the original offloaded FP16 KV bytes, compare evidence hits out of 180 with M6. Also inspect accuracy on 120 old-only questions, the number of identical chunk choices and gains and losses against M6. No equivalence cutoff is assumed. Every retrieval method returns four chunks. There is no trigger.

**Memory accounting.** The index column measures the bytes of one standalone representation for the 76 offloaded chunks, including FP16 scales, dimension IDs or selected head IDs. The reference is the same chunks' uncompressed FP16 keys plus values. Resident KV, restored KV, model weights, allocator overhead, dequantization buffers and other scratch space are excluded. All representations and the full history coexist for comparison. This experiment cannot demonstrate a reduction in peak GPU memory or latency.

## Selection methods

| Method | What changes relative to M6 |
|---|---|
| M6 | All FP16 keys with queries computed from retained context |
| M13 | Signed 8-bit keys, one scale per token and KV head per layer |
| M14 | Two signed 4-bit codes per byte with the same scale granularity |
| M15 | Keep 12 of 64 coordinates with greatest historical variance per layer and KV head |
| M16 | Retain exact keys for 9 of 48 layer and KV-head pairs. Rank by between-chunk mean variance divided by total variance. Include associated query heads |
| M17 | M5 selects eight candidates. Recompute their scores with original keys, approximate the rest with labels in the denominator, then take four from the shortlist |
| M18 | Keep 32 high-variance coordinates and apply packed 4-bit quantization |
| Controls | M2 mean plus three high-norm keys, M5 name-focused M2, oracle with full-context queries, recent, random, never and full |

Coordinate projections retain the original 1/√64 scale. M17 uses question-template name spans in its first stage. Its eight exact-key reads are shown separately and must be available from the original KV store. They are simulated in-place, with no transfer timing. All answers use original keys and values after ranking.

## Reading the tables

Evidence hits count the chunk where the old record starts. Whole-record coverage counts every touched chunk. Overlap is the percentage of four returned chunks shared with M6. A high overlap can reproduce M6's errors. Exact accuracy lowercases and removes terminal periods. The ordered-word check additionally ignores punctuation. The last table shows evidence hit rates for each seed.
