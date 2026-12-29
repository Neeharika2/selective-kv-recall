# Test 4 · Bring back saved KV, or paste the text (RAG)?

**To run:** in the right sidebar set Accelerator to **GPU T4 x2** and Internet to **On**, then **Run All**. Keep this tab open. At the end, click the **test4.zip** link under the last cell. If it does not open, refresh the Output panel and download it from `/kaggle/working`. Keep this notebook private because it contains LoCoMo chat text.

Text search picks four 64-token chunks. Every method then gets **the same chunks** and the same recent text.

| Method | What the model gets |
|---|---|
| kv | Running summary, recent KV, and the chunks' saved KV copied back from CPU memory |
| rag_new | Ordinary RAG. A new short prompt with the chunk text and recent text. It never read the whole chat |
| rag_chat | Running summary and recent KV, with the chunk text pasted before the question |

Each runs twice: with chunks found by text search (`search`) and with the known correct chunks (`correct`), which removes search mistakes.

**This time old KV really leaves the GPU.** It is copied to CPU memory and the full cache is deleted before any question. We record cache memory before and after, copy time, time to first token and total time.

**Data:** the 160 development questions from Test 3. Full and removed answers are copied from Test 3. The kv answers are run again through the real offload path and must match.

**Rule fixed before running, using text-search chunks and both kinds of RAG:**
1. **More accurate:** kv beats both on real chats (97.5% intervals above 0) and is not more than 5 points worse on synthetic data.
2. **Otherwise faster with similar scores:** kv is at most 3 points worse on real chats and 5 on synthetic, and its first token takes at most 80% of the faster RAG's time. This does not prove equal accuracy.
3. **Otherwise:** no clear advantage over RAG.

**Limits.** The whole chat must be read once with full KV before offloading, so peak memory during that first read is not reduced. RAG needs no such read and stores only text. Qwen3.5's fast kernels are not installed here, which slows long reads and may favour kv on speed. Search time is the same for all methods and listed separately.
