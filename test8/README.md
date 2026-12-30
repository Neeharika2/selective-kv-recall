# Test 8 · Our recall against EpiCache at the same GPU memory

**To run:** in the right sidebar set Accelerator to **GPU T4 x2** and Internet to **On**, then **Run All**. Keep this tab open. At the end, click the **test8.zip** link under the last cell. If it does not open, refresh the Output panel and download it from `/kaggle/working`. Keep this notebook private because it contains LoCoMo chat text.

EpiCache ([paper](https://arxiv.org/abs/2509.17396), [code](https://github.com/apple/ml-epicache)) groups a chat into 4 topics, builds one compressed KV cache per topic, and loads the topic closest to the question. We recall 16 small chunks found by text search.

| Condition | How the chat is read | KV visible for an answer |
|---|---|---|
| ours | whole chat with full KV | 16 chunks, their dates, recent chat |
| epi_full | whole chat with full KV | EpiCache topic, **same size as ours** |
| epi_full_4k | whole chat with full KV | EpiCache topic, 4,096 tokens |
| ours_block | in blocks, small GPU cache | same as ours |
| epi_block | in blocks, as in the paper | EpiCache topic, **same size as ours** |
| epi_block_4k | in blocks, as in the paper | EpiCache topic, 4,096 tokens |

`full`, `now4` and `rag8_date` are copied from Test 7. "ours" is run again and must match Test 7.

**EpiCache settings from the paper and code:** 4 topics, segments of 4 messages, 8 guide segments, the authors' guide prompt, Qwen3-Embedding-0.6B, highest attention as the score, free choice of tokens per head, layer budgets with sharpness 1.3, blocks of 2,048.

**Rule fixed before running** (277 answerable questions, 95% intervals, same visible memory):
1. **Better:** ours beats epi_full and ours_block beats epi_block, both with the interval above 0.
2. **Mixed:** only one of the two holds. **EpiCache better:** both intervals are below 0. **Otherwise:** no clear difference.

**Limits, to be reported with the result.**
- This is our adaptation. The authors did not build EpiCache for models with a running summary. Here only the 8 normal attention layers are compressed, and the running summary is kept for both methods.
- Layer budgets are measured on a public-domain novel instead of BookSum.
- Ours stores all old KV in CPU memory. EpiCache stores only 4 small caches, so it needs much less CPU memory.
- The 16-chunk version was picked in Test 7 on these same questions, which favours ours a little.
