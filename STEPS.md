# Execution record

Follow the project in execution order. Experiment numbers here are the notebook names. They do not correspond one-to-one with the original protocol numbering. See [run instructions](RUN.md) for model attachments and inputs.

| Step and purpose | Script or notebook | Evidence and result |
|---|---|---|
| 01 · CPU simulation of ideal selection | [Pilot](kaggle/pilot.py), [summary](summarize.py) | [Raw](results/pilot.json) · [Counts](results/summary.txt). Attention oracle 7/10, full 6/10, no recall 1/10. |
| 02 · CPU label recall | [Recall](recall/recall.py), [evaluation](evaluate.py) | [Raw](results/recall.json). Forced 3/10, gated 1/10. |
| 03 · CPU conversation check | [Recall with LoCoMo](recall/recall.py) | [Summary](results/phase2-summary.txt). Word F1 2.53 forced vs 3.78 without recall on ten questions. |
| 04 · Compare estimated and true attention | [Oracle metrics](oracle_metrics.py) | [Raw](results/recall.oracle.json) · [Replay](results/recall.oracle.curve.json). Mean estimate 6.40% vs 19.82% actual. |
| 05 · Physical offload on T4 | [GPU script](gpu-run/recall.py), [notebook](KV-Label-Recall-GPU.ipynb) | [Screenshot](results/t4-notebook-output.png). Offloaded 69 chunks. Forced 2/10, automatic 1/10. Raw JSON missing. |
| 06 · E3 CPU selector comparison | [Study](e3/study.py), [check](e3/verify.py) | [CPU](results/e3/comparison.csv). M1 and M5 tied at 43/100. |
| 07 · E3 GPU repeat | [Notebook](e3/kaggle/E3.ipynb) | [Transcribed GPU table](results/e3/cuda-comparison.csv) · [Screenshot](results/e3/cuda-output.png). M1 43/100, M5 42/100, full 55/100. |
| 08 · E3.1 shuffled histories | [Notebook](e31/kaggle/E31.ipynb), [study](e31/study.py) | [Reconstructed table](results/e31/README.md). M5 found 20/180 old record starts, oracle 92/180. |
| 09 · E3.2 compact indexes | [Notebook](e32/kaggle/E32.ipynb), [study](e32/study.py) | [Reconstructed table](results/e32/README.md). M17 found 26/180 vs 37/180 for exact keys. |
| 10 · E4 calibrate missing attention | [Builder](e4/build.py), [core](e4/core.py) | [Notebook summaries](results/e4/README.md). Lower estimation error, both coverage tests failed. Original raw ZIP unavailable. |
| 11 · E4.1 generation and budget audit | [Builder](e41/build.py), [experiment](e41/experiment.py) | [Synthetic](results/e41/custom-summary.csv) · [LoCoMo](results/e41/locomo-summary.csv). Full synthetic value hits rose from 0/50 at eight tokens to 38/50 at 32. |
| 12 · E4.2 insert known records | [Notebook](e42/kaggle/E42.ipynb), [audit](e42/audit.py) | [Results](results/e42/README.md). Forced evidence 48/50 vs zero for M2 and replacement control at four chunks. |
| 13 · E4.3 test text labels | [Index](e43/labels.py), [check](e43/check.py) | [Coverage](results/e43/coverage.csv). On fresh histories name alone covered 5/50 vs 50/50 with field. |
| 14 · E4.3 measure answer quality | [Notebook](e43/kaggle/E43.ipynb), [run](e43/run.py) | [Results](results/e43/README.md). Hybrid returned 48/50 original and 36/50 fresh correct values. |
| 15 · E4.4 change to Qwen3-4B | [Notebook](e44/kaggle/E44.ipynb), [Python](e44/E44.py) | [Results](results/e44/README.md). Hybrid 92/100, full 92/100, name + field 96/100 by value. |
| 16 · E4.5 retain system message | [Notebook](e45/kaggle/E45.ipynb), [Python](e45/E45.py), [test](e45/test.py) | Prepared. All 400 input selections validated. No complete GPU results available. |
| 17 · Review saved answer pairs | [Audit](tools/audit.py) | [48 comparisons](results/paired_comparisons.csv). Four wins and four losses against full history on E4.4. |
| 18 · Post-hoc text search baseline | [BM25](tools/bm25_coverage.py) | [Selections](results/bm25_coverage.csv). 36/50 original and 28/50 fresh records covered. No decoding. |

Steps 1–14 used Qwen2.5-0.5B-Instruct. The synthetic sets, scorers and models changed during development. Compare rows within each experiment. “Oracle” ranks full attention, while “forced evidence” uses annotated positions. The hardware run is the only direct transfer observation in this index.
