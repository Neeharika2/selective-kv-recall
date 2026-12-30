# Test 9 · Real GPU memory and speed as the chat grows

**To run:** in the right sidebar set Accelerator to **GPU T4 x2** and Internet to **On**, then **Run All**. Both GPUs run Qwen3.5-4B and share the chats. Keep this tab open. At the end, click the **test9.zip** link under the last cell. If it does not open, refresh the Output panel and download it from `/kaggle/working`. Keep this notebook private because it contains LoCoMo chat text.

Until now we mostly counted *visible* KV. Here the old KV **really leaves the GPU while the chat is being read**, and we measure the highest GPU memory and the time from question to answer.

**Chat lengths:** 1, 2 and 4 chats joined (about 22,000, 44,000 and 88,000 tokens). The chat we ask about comes first, so its facts get older as the history grows. Same 177 questions and prompt as Test 8B, asked at every length.

| Condition | Meaning |
|---|---|
| full | the whole chat's KV stays on the GPU |
| load_all | the whole chat's KV waits on the CPU and is all copied back for each question (first 5 questions per chat) |
| ours | KV is sent to the CPU while reading. Only 16 chunks and their dates return |
| rag8, rag16 | the same search, but the model reads the text of 8 or 16 chunks |
| ragchat16 | the text of 16 chunks is added to the running chat, so the recent part is not read again |

**What is measured:** the clock starts at the question and includes the search, the copy from the CPU and reading. Peak GPU memory is above the model's own size, which is reported separately.

**Rule fixed before running, at the longest length:**
1. **Accuracy:** ours is at most 5 points below the whole chat.
2. **Memory:** ours needs at most half of the whole chat's peak GPU memory, counting both reading and answering.
3. **Speed:** the first word comes in at most 80% of the time of the fastest RAG version.

**Limits.** Long histories are joined from separate chats, not one real long chat. Only Qwen3.5-4B is used, because Qwen2.5-3B stops at 32,768 tokens. The number of chunks (16) was chosen on earlier tests with these questions. Trick questions are not included. The library copies the KV when each word is added, which slows the whole-chat condition more than a specially tuned program would. Medians over chats are used for times.
