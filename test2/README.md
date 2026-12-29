# Test 2 · Can the labels find the right chunks?

Test 1 showed that Qwen3.5-4B forgets old facts when their KV is removed, and that restoring the right chunks fixes it. Those positions were known in advance. Here each method must choose four 64-token chunks by itself.

| Method | How it chooses |
|---|---|
| mean | One average key per chunk |
| labels | Average key + the three longest keys (the proposal) |
| exact | All stored keys, using a question that has only seen recent KV |
| oracle | True attention with the full cache. Not usable in practice |
| recent | The newest removed chunks |
| bm25 | Ordinary text search |
| evidence | The known correct chunks, as in Test 1 |

`+date` repeats evidence, labels and bm25 on LoCoMo with each chosen chunk's session date added. This is a few more tokens, so compare it with its own version without dates.

**Same as Test 1:** model revision, 150 development questions, prompts, scoring and visible recent text. Full, removed and random answers are copied from Test 1. Evidence is run again to confirm the two runs agree. The notebook contains LoCoMo text, so keep it private.

**Rule fixed before running, for each dataset:** the labels pass if they recover at least half of the loss that the correct chunks recover, and beat random and recent (95% intervals above 0). The proposal's own target is reported beside it: at least 50% of missing attention, and twice recent.

Labels are uncalibrated and scored on the question's own tokens. `token_choice.csv` also shows how often evidence is found using the whole message or only its last token. That table is exploratory. Full KV stays on the GPU, so no memory saving is measured.
