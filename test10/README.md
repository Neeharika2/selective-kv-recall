# Test 10 · 10 times less CPU memory, and closing the gaps

**To run:** in the right sidebar set Accelerator to **GPU T4 x2** and Internet to **On**, then **Run All**. Both GPUs run Qwen3.5-4B and share the chats. Keep this tab open. At the end, click the **test10.zip** link under the last cell. If it does not open, refresh the Output panel and download it from `/kaggle/working`. Keep this notebook private because it contains LoCoMo chat text.

Our method needs little GPU memory, but the old KV takes 2.7 GB of CPU memory for a long chat. This test tries two ideas from recent papers.

1. **Compress the KV on the CPU.** `4bit` stores each number in 4 bits. `tc10` and `tc20` follow the idea of KVTC (arXiv 2511.01815): learn from ordinary books which directions of the KV matter, and give the bits to those.
2. **Close the gaps.** Recalled chunks normally keep their old positions, with large gaps between them. `closed` gives all visible tokens neighbouring positions (RoPERelay, arXiv 2610.21126).

| Condition | Meaning |
|---|---|
| full | the whole chat on the GPU, with lighter attention. This also repairs Test 9 at the longest length |
| ours_raw | our method as in Test 9 |
| ours_4bit, ours_tc10, ours_tc20 | the same, with about 3.6, 10 or 20 times less CPU memory |
| closed_raw, closed_4bit, closed_tc10, closed_tc20 | the same four, with the gaps closed |
| rag8, rag16 | the same search, but the model reads the text of 8 or 16 chunks |

**Questions:** the same 177 as in Tests 8B and 9, for 1 and 4 joined chats (about 21,000 and 85,000 tokens).

**Rule fixed before running, on the average of both lengths:**
1. **Gaps:** closing them helps only if closed_raw beats ours_raw with the whole 95% interval above 0.
2. **Compression keeps accuracy** if it loses at most 2 points against ours_raw and the 95% interval stays above -5. If closing the gaps helps, this is checked on the closed versions.
3. **Goal:** at least 10 times less CPU memory with accuracy kept.

**Limits.** This is our own simpler version of KVTC: every token uses the same number of bytes and there is no final zip step, so single tokens can be fetched quickly. CPU memory counts the stored KV only. While reading, this test also keeps the normal copy so that all versions start from the same KV. The compression is learned from three public-domain books, not from chats. These questions were used in earlier tests, so the winner still needs the final unseen test.
