# Test 7 · Better search: does it give better answers?

**To run:** in the right sidebar set Accelerator to **GPU T4 x2** and Internet to **On**, then **Run All**. Keep this tab open. At the end, click the **test7.zip** link under the last cell. If it does not open, refresh the Output panel and download it from `/kaggle/working`. Keep this notebook private because it contains LoCoMo chat text.

**Checked before this run, without Qwen:** how often the search picks every chunk that is needed, on the two chats not used for choosing.

| Search | 4 chunks | 8 chunks |
|---|---|---|
| Word search used so far | 24% | 31% |
| Search by meaning (best small model) | 36% | 49% |
| **Improved word search** | **53%** | **65%** |

The improved search looks at each chunk together with its date and a little text on both sides, and matches word stems. Only the chunk itself is brought back.

| Condition | What is visible besides the recent chat |
|---|---|
| full | the whole chat |
| now4 | 4 chunks from the current search |
| new4, new8 | 4 or 8 chunks from the improved search |
| new8_date, new16_date | the same, plus the KV of each chunk's date line |
| now4_random4 | current search plus 4 random chunks. Shows whether more text alone helps |
| correct8_date | the correct chunks, filled up to 8, plus dates |
| rag8_date | the text of the new8 chunks and their dates, pasted into a new prompt |

**Questions:** the 100 from Tests 1 to 4, and 260 new ones (200 answerable, 60 trick) from conv-48 and conv-49.

**Rule fixed before running**, on conv-48 and conv-49 only (95% intervals):
1. **Works:** new8_date beats now4 by at least 5 points with the interval above 0, also beats now4_random4 with the interval above 0, and loses at most 10 points on trick questions.
2. **Partly:** it beats now4 with the interval above 0, but another condition fails.
3. **Does not improve answers:** anything else.

**Limits.** Development chats, one model. Old KV is hidden here instead of moved, because Test 4 showed that both give identical answers. Times therefore leave out searching and copying.
