# E4.3 · Automatic recall with project names and fields

27 December 2026 · Qwen2.5-0.5B-Instruct on CUDA · 100 synthetic questions · 700 responses

**The automatic hybrid reproduced all 50 original E4.2 forced selections and answers.** It found the complete record in all 50 fresh histories too. The requested value appeared in 48/50 original answers and 36/50 fresh answers.

## Results

Each cell gives a count out of 50. Coverage requires every chunk overlapping the annotated line. A value match requires one distinct matching known color or four-digit code. This heuristic can miss ambiguity or negation. Hybrid strict value-only exact match was 0/50 on both sets.

| Method | Original coverage | Original value | Fresh coverage | Fresh value |
|---|---:|---:|---:|---:|
| No recall | 0 | 0 | 0 | 0 |
| Calibrated M2 | 0 | 0 | 1 | 1 |
| Name | 50 | 49 | 5 | 6 |
| Name + field | 50 | 49 | 50 | 34 |
| Hybrid | 50 | 48 | 50 | 36 |
| Forced reference | 50 | 48 | 50 | 36 |
| Full history | 50 | 38 | 50 | 24 |

Four-chunk selectors operated on 64-token chunks. The automatic index stores a name hash, chunk range and field flags derived from history text. It scans three-word names and recognizes a fixed list of field synonyms. Name + field fills remaining slots with recent chunks. Hybrid fills them with M2. Forced uses annotated locations and fills with M2. Equal selections share one decode within E4.3. The earlier E4.2 original run provides a separate answer comparison.

On fresh questions, hybrid gained 17 answers and lost 5 relative to full history. Against name + field it gained 5 and lost 3. The small net gain of two answers cost an average of 3,514,368 additional M2 label bytes per history, on top of 858.52 packed index bytes. Name + field alone scored one more correct value on the original set. This experiment kept full KV available, so it gives no end-to-end transfer or memory-saving measurement.

## Examples and diagnosis

- Original question “What is the badge color for Sage Lake Park?” Hybrid selected [0, 21, 22, 95] and returned “The badge color for Sage Lake Park is ruby.” The requested value was ruby.
- Fresh question “Give me the entry number for Sage Ridge Park.” Hybrid selected [0, 4, 5, 81], including record chunks 4 and 5. It answered “The entry number for Sage Ridge Park is 10.” The expected code was 5650.

| Fresh question wording | Hybrid correct values |
|---|---:|
| “Which hue …” | 4/9 |
| “Which PIN …” | 4/9 |
| “Give me the entry number …” | 4/8 |
| “Tell me the badge colour …” | 8/8 |
| “For …” with badge color or access code | 16/16 |

Only one fresh hybrid output reached the generation cap. Different facts were used across templates, so wording is a hypothesis. The fresh examples retain exact project names and use a known field vocabulary. Generalization to natural conversations remains untested.

## Proposed E4.4

Ask about each fresh fact using both its original wording and a standardized “access code” or “badge color” question. Freeze the same retrieved chunks and decoding settings for both. Compare paired gains, losses and strict format compliance for name + field and hybrid separately. Keep new histories for later confirmation.

[Summary CSV](summary.csv) · [All answers](answers.csv) · [Original archive](e43-results.zip) · [Preliminary selection check](selection-check.md)
