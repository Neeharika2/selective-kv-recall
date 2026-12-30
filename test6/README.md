# Test 6 · A two-step trigger: when to bring back old KV, and when to reject it

**To run:** in the right sidebar set Accelerator to **GPU T4 x2** and Internet to **On**, then **Run All**. Keep this tab open and run nothing else, because times are measured. At the end, click the **test6.zip** link under the last cell. If it does not open, refresh the Output panel and download it from `/kaggle/working`. Keep this notebook private because it contains LoCoMo chat text.

**Step 1, before recall:** the model answers from the running summary and recent chat. If it says "unknown", text search brings back 4 old chunks from CPU memory.
**Step 2, after recall:** the model is asked whether the visible chat really states its new answer. If support is too weak, the answer becomes "unknown".

Old KV really leaves the GPU, as in Test 4. The five development chats are stopped at 12 moments each, as in Test 5.

| Question type | Where the answer is | Correct result |
|---|---|---|
| old | in the removed part | the answer |
| recent | in the text still on the GPU | the answer, without recall |
| never | not said yet | unknown |
| trick | nowhere, but the old part has something similar | unknown |

**Compared:** never recall, always recall (our current system), step 1 only, both steps, both steps using plain confidence instead of the question, RAG with and without the same two steps, the full chat, and a perfect trigger.

The limit for "too weak" is learned on the other four chats only: the best mean of the old and trick scores.

**Rule fixed before running** (two steps against always recall, 95% intervals):
1. **Works:** trick questions improve by at least 15 points with the interval above 0, old and recent questions each lose at most 3 points, and at most 20% of recent questions are recalled.
2. **Trade-off:** trick questions improve with the interval above 0, and so does the average of the four types.
3. **Does not help:** anything else.

**Limits.** Step 1 was chosen after seeing Test 5 on the same chats, so this is still development data. The "answer" time includes both steps, so the first word appears later than with plain recall. "Never" assumes the dataset lists every place where a fact is said.
