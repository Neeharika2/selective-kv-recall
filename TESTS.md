# Tests 1 to 4 on Qwen3.5-4B

All scores are development results: 77 answerable LoCoMo questions from 3 real chats, plus made-up chats (50 in Tests 1 and 2, 60 new ones in Tests 3 and 4). The last five LoCoMo chats are unused. Chunks are 64 tokens, 4 are recalled per question, and at least 256 recent tokens stay visible.

| Test | Question | Result (real chats, out of 100) | Code | Scores |
|---|---|---|---|---|
| 1 | Is old KV needed, and does recall work? | Full 50.7, old KV removed 2.1, correct chunks 53.2 | [q35](q35) | [results](results/test1) |
| 2 | Can small KV labels find the chunks? | Labels 13.4, text search 40.3, real attention 47.7 | [test2](test2) | [results](results/test2) |
| 3 | Can better labels beat text search? | Improved labels 27.8, text search 40.3. **Labels dropped** | [test3](test3) | [results](results/test3) |
| 4 | Is saved KV worth using instead of RAG? | KV 40.3, RAG 32.8 and 36.6. First token 0.10 s against 0.50 s and 0.25 s | [test4](test4) | [results](results/test4) |

**Test 4 decision, by the rule fixed before running:** KV recall is faster with similar scores. Higher accuracy than RAG is not proven.

**Memory in Test 4:** old KV really moved to CPU memory. The chat cache on the GPU fell from 607 to 63 MiB. Including the 8 GiB model, that is about 6% less.

## Known limits
- Text search finds none of the evidence for 29 of the 77 real-chat questions.
- When the chat has no answer, KV recall says "unknown" for 10 of 23 questions. The two RAG versions do so for 18 and 15.
- The whole chat must be read once with full KV before it is moved.
- Fast Qwen3.5 kernels were not installed, which may favour KV recall on speed.

## Running
`r1/study.py` holds the LoCoMo scoring that every test reuses. The rest of `r1` was never run.
Each folder has a `build.py` that creates its Kaggle notebook and a `test.py` with local checks. Tests 2 to 4 also read earlier raw results from `runs/`. Notebooks and raw answers contain LoCoMo chat text, so they are not in Git.
