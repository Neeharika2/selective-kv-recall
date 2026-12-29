# Test 3 · Choose the final way to pick chunks

**To run:** in the right sidebar set Accelerator to **GPU T4 x2** and Internet to **On**, then **Run All**. Keep this tab open. At the end, click the **test3.zip** link under the last cell. If it does not open, refresh the Output panel and download it from `/kaggle/working`. Keep this notebook private because it contains LoCoMo chat text.

Test 2 showed that the labels mostly pick the start of the chat, whatever the question is, and that text search does much better.

| Method | How it picks four chunks |
|---|---|
| first | Always the first four. The baseline Test 2 was missing |
| bm25 | Text search. The one to beat |
| labels | The original labels |
| labels_fixed | Labels, corrected by how much each chunk attracts eight general questions |
| two_step | Two by text search. The question reads them, then corrected attention picks two more |
| oracle, evidence | Best by true attention, and the known correct chunks. For reference only |

**Data:** the same 100 LoCoMo development questions, plus 60 new synthetic chats. Their facts are spread from the start to 94% of the chat, and half of the questions use different words from the chat.

**Rule fixed before running:** a new method replaces text search only if it beats it on real chats (97.5% interval above 0) and is not more than 5 points worse on synthetic data. Otherwise we use text search and stop changing the labels.

**Notes.** The second step uses all stored keys, not the small labels, so a win would still need an efficient way to search keys on the CPU. LoCoMo answers for full, removed, random, evidence, labels and oracle are copied from Tests 1 and 2. Text search is run again to confirm agreement. Full KV stays on the GPU, so no memory saving is measured.
