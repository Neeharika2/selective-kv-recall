# Reproducing the pilot

## 1. Review the saved results

Use Python 3.12. The requirements file records the local CPU stack. The Kaggle runs used their own CUDA environments. Check each archive's environment file before interpreting differences.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt nbformat pandas matplotlib
python -m unittest -v test_recall
python e3/verify.py
python e42/verify.py
python tools/audit.py
```

The last command checks the three saved synthetic archives and regenerates [paired results](results/paired_comparisons.csv). It needs no weights, credentials or GPU. The intervals describe these development questions.

## 2. Check tokenizer-dependent measurements

Set E4_MODEL to a local Qwen2.5-0.5B-Instruct tokenizer directory and QWEN3_TOKENIZER to a local Qwen3-4B tokenizer directory. For scripts that load weights, use complete model directories. The original sources are [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [Qwen3](https://huggingface.co/Qwen/Qwen3-4B).

```bash
python e43/verify.py
python e44/verify.py
python tools/bm25_coverage.py
python e44/test.py
python e45/test.py
```

The two final tests use tiny random Qwen3 weights. They check attention reconstruction and paired cache selection. They do not produce benchmark scores.

## 3. Run experiments

Follow [STEPS](STEPS.md) in order for the historical sequence. For the CPU label test use the commands in [PILOT](PILOT.md) with fresh output paths. The first oracle script expects Kaggle's mounted model layout. For a local run, use a copy of that script and point its model path at a local directory. The original raw pilot outputs are preserved.

For each standalone GPU notebook use a private Kaggle session, attach the exact model listed in its kernel-metadata.json and select T4 x2. Only one device is used. E3 through E4.3 use Qwen2.5-0.5B-Instruct. E4.4 and E4.5 use Qwen3-4B, non-thinking. Run all cells and retain the final output archive. Preserve any intermediate checkpoint separately. A saved notebook version alone may have no downloadable output.

The LoCoMo dataset and text-bearing notebooks for E4 and E4.1 stay local. Generate those notebooks after obtaining the same data. The builders also refresh their local readmes and metadata. Run in a scratch checkout.

```bash
mkdir -p data
curl -fLsS https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json -o data/locomo10.json
echo '79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4  data/locomo10.json' | sha256sum -c -
python e4/build.py
python e41/build.py
```

Other delivered notebooks run independently. To regenerate them from source, use the builders in order E3, E3.1, E3.2, E4, E4.1, E4.2, E4.3, E4.4 and E4.5. E3 uses build_notebook.py and the rest use build.py. Later builders read previous notebooks and archived synthetic outputs. The E4.5 builder freezes E4.4's exact four-chunk selections. Its output should contain 400 rows and 200 pairs. Review baseline drift and the identical-input hybrid control before interpreting changes.

## 4. Evidence boundaries

The early T4, E3 CUDA, E3.1, E3.2 and E4 records lack complete original per-question outputs. Screenshots and displayed summaries support those aggregate numbers. LoCoMo raw text and outputs containing it remain outside Git. Raw synthetic E4.2–4.4 archives are included. Keep run outputs separate from archived results, record model versions and publish updated results with their own environment file.
