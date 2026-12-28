# E4.2 · Evidence-guided recall

[Private notebook](kaggle/E42.ipynb) · Qwen2.5-0.5B-Instruct · 50 synthetic histories · 32 generated tokens

Use the attached model with a Kaggle T4 session and Run All. The notebook regenerates E4.1 histories, replays the stored calibrated M2 rankings, and decodes every comparison again. It does not need the E4.1 archive. Download e42-results.zip after the counter reaches 50. Earlier archives are partial checkpoints.

## Verified before generation

Token offsets place each complete record across two 64-token chunks. The annotated record includes both a code and a color. A single question may only need part of that record. The earlier E4.1 hit measure checked the first chunk alone.

| Budget | Original M2 complete records | Forced complete records | Random control complete records |
|---|---:|---:|---:|
| 4 | 0/50 | 50/50 | 0/50 |
| 8 | 0/50 | 50/50 | 0/50 |

At four chunks every forced selection replaces two chunks. At eight chunks 48 selections replace two and two selections replace one. The control drops exactly the same chunks and adds the same number of non-record chunks from a deterministic random draw. Both arms keep the original chronological order. The forced condition uses known record locations and cannot serve as a deployable selector.

## Read the results

Compare forced with original M2 and control within each budget. Report paired gains and losses on unique-value detection together with strict exact matches. Review complete answer text for negations or guesses. Inspect baseline differences from E4.1 and compare against full history. A gain over both comparisons supports working on record selection. Weak forced results warrant checking how much surrounding context the model needs. No gate or device transfers are tested.

For local verification, build.py requires nbformat, the E4.1 notebook and results/e41/custom.json. Set E4_MODEL to the local model directory and E42_OUT to an isolated output directory before running test.py. This checks selection for every history and runs all eight conditions on just the first example.

The local smoke.py test used the complete first history and a tiny randomly initialized model to verify code paths and archive creation. The full-weight CPU replay was interrupted. No E4.2 model performance is reported yet.
