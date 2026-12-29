# Q1 · Does Qwen3.5-4B still need its old KV cache?

Qwen3.5-4B has 32 layers. Eight store a normal KV cache. The other 24 keep a fixed-size running summary of everything read, which cannot be split into chunks. If that summary already remembers old facts, bringing KV back has little value. This must be settled before testing labels.

| Condition | Running summary | KV visible in the 8 attention layers |
|---|---|---|
| full | Whole history | All |
| removed | Whole history | System message + last 256 or more tokens |
| random | Whole history | As removed, plus random old chunks |
| evidence | Whole history | As removed, plus the chunks holding the answer |
| recent_text | Only system message + recent text | Same recent text, read fresh |

Random and evidence use the same number of 64-token chunks: four, or more when the evidence spans more. The system message is always visible.

**Data:** development questions only. 50 synthetic histories (E4 seed 0, items 0-49) and the 100 LoCoMo questions from E4. The notebook contains LoCoMo text, so keep it private. Photos are omitted.

**Scoring:** synthetic answers must contain exactly one matching value. LoCoMo uses stemmed word F1 following its category rules, and is not comparable with published scores. Main results use answerable questions with evidence in the removed part.

**Rule fixed before running, for each dataset:**
1. Full must beat recent_text by at least 20 points (95% interval above 10). Otherwise the test is not usable.
2. Removing old KV must cost at least 10 points (interval above 0). Otherwise there is little to recall.
3. The evidence chunks must repair at least half that loss (interval above 0). Then continue to label tests.

Evidence positions are known here, so this measures the best case for recall, not an automatic method. Full KV stays on the GPU, so no memory saving is measured. LoCoMo questions share three conversations, so its intervals are optimistic.
