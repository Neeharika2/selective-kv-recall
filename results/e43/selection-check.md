# E4.3 · Automatic selection check

27 December 2026 · Local tokenizer and retrieval check · Four 64-token chunks per question

| Selector | Original records fully covered | Fresh records fully covered |
|---|---:|---:|
| Name with recent fallback | 50/50 | 5/50 |
| Name and field with recent fallback | 50/50 | 50/50 |
| E4.1 calibrated M2 | 0/50 | Pending GPU run |
| Name and field with M2 fallback | 50/50 | Pending GPU run |

The original hybrid retrieved exactly the same four chunks as the forced E4.2 condition on all 50 questions. Those prior generations contained 48 correct values. E4.3 generation scores remain pending. On Sage Lake Park the hybrid selected chunks 0, 21, 22 and 95, including both parts of the record.

The index hashes three-word title-case names and stores the first and last chunk of each matching line, plus a code/color flag. Each posting uses 13 bytes. Packed metadata used 273 bytes per original history and 858–871 bytes per fresh history. The hybrid also needs M2 labels. The CSV index_bytes column counts only added packed metadata. Full KV stays available in the notebook. No transfer or memory savings have been measured.

Fresh questions use 50 unused synthetic histories with alternate phrasings, similar project names, extra schedule mentions and facts placed at different positions. The name stays intact and the known field vocabulary includes the paraphrases. This tests repeated mentions in a controlled template. It does not establish real conversation performance. The answer and annotated span are excluded from automatic selection.

[Selection records](coverage.csv) · [Private Kaggle notebook](https://www.kaggle.com/code/neeharika1220/kv-e43-entity-recall/edit)

The local smoke test used tiny random weights on one example per split. The full run should produce 700 rows, 50 per method per split, in e43-results.zip.
