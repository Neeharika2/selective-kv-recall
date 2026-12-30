# Tests 1 to 10 on Qwen3.5-4B

All scores so far are development results. The last five LoCoMo chats are unused and kept for one final test.

## Tests 1 to 4

77 answerable LoCoMo questions from 3 real chats, plus made-up chats (50 in Tests 1 and 2, 60 new ones in Tests 3 and 4). Chunks are 64 tokens, 4 are recalled per question, and at least 256 recent tokens stay visible.

| Test | Question | Result (real chats, out of 100) | Code | Scores |
|---|---|---|---|---|
| 1 | Is old KV needed, and does recall work? | Full 50.7, old KV removed 2.1, correct chunks 53.2 | [q35](q35) | [results](results/test1) |
| 2 | Can small KV labels find the chunks? | Labels 13.4, text search 40.3, real attention 47.7 | [test2](test2) | [results](results/test2) |
| 3 | Can better labels beat text search? | Improved labels 27.8, text search 40.3. **Labels dropped** | [test3](test3) | [results](results/test3) |
| 4 | Is saved KV worth using instead of RAG? | KV 40.3, RAG 32.8 and 36.6. First token 0.10 s against 0.50 s and 0.25 s | [test4](test4) | [results](results/test4) |

**Test 4 decision, by the rule fixed before running:** KV recall is faster with similar scores. Higher accuracy than RAG is not proven.

**Memory in Test 4:** old KV really moved to CPU memory. The chat cache on the GPU fell from 607 to 63 MiB. Including the 8 GiB model, that is about 6% less.

## Tests 5 to 10

These use five development chats. Tests 5 and 6 have their own question sets, Tests 7 and 8 use 277 answerable and 83 trick questions, and Tests 8B, 9 and 10 use 177 answerable ones. Compare scores only within the same test.

| Test | Question | Result | Code | Scores |
|---|---|---|---|---|
| 5 | Can the running summary tell when recall is needed? | No clear gain: 0.706 with it, 0.700 without (0.5 is guessing) | [test5](test5) | [results](results/test5) |
| 6 | Does a two-step automatic trigger work? | Trade-off: old-chat questions fell from 35.0 to 19.5, trick questions rose from 49.3 to 90.9. **Trigger dropped** | [test6](test6) | [results](results/test6) |
| 7 | Can text search be better? | Yes: 36.4 to 49.8 with word stems, dates, nearby text and 16 chunks. Full chat 51.0 | [test7](test7) | [results](results/test7) |
| 8 | Ours against our copy of EpiCache | Ours far ahead, but our prompt was partly unfair to EpiCache. **Use Test 8B instead** | [test8](test8) | [results](results/test8) |
| 8B | The same with the EpiCache authors' prompt, on two models | Same visible KV: 34.1 against 14.4 (Qwen2.5-3B) and 53.9 against 15.7 (Qwen3.5-4B) | [test8b](test8b) | [results](results/test8b) |
| 9 | Real GPU memory and speed from 21K to 85K tokens | Reading takes 412 MiB at every length (full chat: 4,222 MiB at 85K). First word 0.12 s against 0.73 s for the fastest RAG | [test9](test9) | [results](results/test9) |
| 10 | Can the KV on the CPU be smaller? | 4-bit: 3.6 times smaller with no clear change (+0.4). 10 times smaller lost 3.9 points, so it failed our rule | [test10](test10) | [results](results/test10) |

**Method kept for the final test:** improved text search, 16 chunks with their dates, 4-bit KV in CPU memory, recall for every question, original positions.

- EpiCache here is our own copy of the method, not the authors' program. On Qwen2.5-3B with 4,096 tokens it keeps 59% of the full chat's score, against 63% in their paper.
- In Test 9 the full chat ran out of memory while answering at 85K tokens, because of our attention step. Test 10 repaired this: full chat 48.6, ours 51.9, and 53.5 with 4-bit KV.
- GPU memory is on top of the 8 GB model.

## Known limits
- Accuracy is about the same as RAG, not better. RAG refuses more trick questions (64% against 33% in Test 8).
- Old KV needs much more CPU memory than text: 751 MiB with 4-bit at 85K tokens.
- The whole chat must be read once.
- Settings were chosen on these same questions, so the final unseen test is still needed.
- Long histories in Tests 9 and 10 are several chats joined together.
- Most results use one model.

### Limits specific to Tests 1 to 4
- Text search finds none of the evidence for 29 of the 77 real-chat questions.
- When the chat has no answer, KV recall says "unknown" for 10 of 23 questions. The two RAG versions do so for 18 and 15.
- The whole chat must be read once with full KV before it is moved.
- Fast Qwen3.5 kernels were not installed, which may favour KV recall on speed.

## Running
`r1/study.py` holds the LoCoMo scoring that every test reuses. The rest of `r1` was never run.
Each folder has a `build.py` that creates its Kaggle notebook and a `test.py` with local checks. Tests 2 to 10 also read earlier raw results from `runs/`. Notebooks and raw answers contain LoCoMo chat text, so they are not in Git.
