# Test 8B · Was our EpiCache comparison fair?

**To run:** in the right sidebar set Accelerator to **GPU T4 x2** and Internet to **On**, then **Run All**. Both GPUs are used, one model on each. Keep this tab open. At the end, click the **test8b.zip** link under the last cell. If it does not open, refresh the Output panel and download it from `/kaggle/working`. Keep this notebook private because it contains LoCoMo chat text.

In Test 8 our version of EpiCache kept only 40% of the full chat's score with 4,096 tokens. The paper reports 63% to 90%. This test looks for the reason.

**What changes:** both methods now use the authors' own chat format, system message and question prompt, which never asks for "unknown". We also run **Qwen2.5-3B**, a model from their paper, next to Qwen3.5-4B.

| Condition | Meaning |
|---|---|
| full | the whole chat |
| ours, ours_block | our 16 chunks, after reading the whole chat or reading in blocks |
| epi_block, epi_block_4k | EpiCache as in the paper, at our size or 4,096 tokens |
| epi_full, epi_full_4k | EpiCache after reading the whole chat |
| epi_even_4k | the same, with equal memory for every layer and head |
| exact, exact_4k | the real question chooses the tokens. The upper limit for EpiCache's way of choosing |

**Rule fixed before running:**
1. **Fair copy:** on Qwen2.5-3B, epi_block_4k keeps at least 50% of the full chat's score (paper: 63%). If not, we make no claim against EpiCache.
2. **If fair:** ours is better where ours_block beats epi_block at the same memory with the 95% interval above 0. We report whether this holds on both models, one, or none.

**Questions:** 177 answerable ones from Test 8 (77 earlier, 100 from conv-48 and conv-49).

**Limits.** The authors' program needs a GPU feature (FlashAttention) that Kaggle's T4 does not support, so this is still our own rewrite. Their paper uses all 10 chats and a slightly different word-matching score, so we compare shares of the full score, not exact numbers. Topic matching uses the plain question, and the layer calibration uses a public-domain novel instead of BookSum.
