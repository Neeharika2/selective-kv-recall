# Test 5 · Can the model tell when it needs its old KV back?

**To run:** in the right sidebar set Accelerator to **GPU T4 x2** and Internet to **On**, then **Run All**. Keep this tab open. At the end, click the **test5.zip** link under the last cell. If it does not open, refresh the Output panel and download it from `/kaggle/working`. Keep this notebook private because it contains LoCoMo chat text.

Old KV is removed, as in Test 4. The model reads a question **once, before any recall**, and we check whether its signals show that old KV is needed. No answers are generated.

| Question type | Where the answer is | Recall? |
|---|---|---|
| old | in the removed part | yes |
| recent | in the text still on the GPU | no |
| never | not said yet | no |
| trick | nowhere, but the old part mentions something similar | no |

**Fair design.** We stop each chat at 12 moments and ask questions at each one. The same question can be "never", "recent" or "old" at different moments, so its wording does not give the answer away. Questions are compared only with others from the same moment, so chat length cannot help either. Every score comes from a rule learned on the other four chats.

**Signals:** word search, model confidence, and the **running summary** (what the 24 running-summary layers return while reading the question).
**Checks on the summary:** another chat's summary, a model that saw only the recent text, and the question with no chat.

**Score:** 0.5 is guessing and 1.0 is perfect. Word search was measured before this run: 0.96 against recent, 0.80 against never, 0.50 against trick.

**Rule fixed before running** (all intervals are 95%):
1. **Summary signal works:** average at least 0.75, and it beats search, confidence, the recent-text-only model and the question alone, with every interval above 0.
2. **Helps on trick questions:** at least 0.60 there, and it beats the same four there, with every interval above 0.
3. **Only a simpler trigger:** neither holds, but search or confidence averages at least 0.75.
4. **No useful signal:** none of these.

**Limits.** Five development chats, one model. "Never" assumes the dataset lists every place where a fact is said. This tests the signal, not the finished trigger.
