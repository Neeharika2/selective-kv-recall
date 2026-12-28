# Selective KV recall pilot

The original oracle script and its outputs are in `kaggle/` and `results/pilot.json`. The second experiment is in [recall/recall.py](recall/recall.py). Each question starts from the same immutable history. This is a Qwen2.5 single-history prototype, with no incremental message write-back.

## Reproduce

Use Python 3.12 and the packages in requirements.txt. The local tests used CPU PyTorch. Choose a CUDA build for an NVIDIA system. Set MODEL to a local copy of Qwen/Qwen2.5-0.5B-Instruct. Kaggle uses the attached offline model instead. Run from this directory.

```bash
python -m unittest -v test_recall
mkdir -p data results
curl -fLsS https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json -o data/locomo10.json
python recall/recall.py --model "$MODEL" --out results/synthetic-new.json
python oracle_metrics.py results/synthetic-new.json --model "$MODEL"
python evaluate.py results/synthetic-new.oracle.json
python recall/recall.py --model "$MODEL" --locomo data/locomo10.json --out results/dev-new.json
python oracle_metrics.py results/dev-new.json --model "$MODEL" --locomo data/locomo10.json
python evaluate.py results/dev-new.oracle.json
```

LoCoMo here uses text-only transcripts, answer-bearing questions and a seed-0 shuffle. The first two shuffled conversations are reserved for calibration, the next three for development and the last five remain unused. Default development index 0 is conv-30. These ten-question diagnostics use simple lowercase word-overlap F1. Do not compare them to official benchmark scores. The full protocol requires larger stratified samples and category-aware scoring.

## How the experiment works

Prefill history in 256-token blocks, keeping the absolute positions. Reserve four sink tokens, 256 recent tokens, partial blocks and eight chunks of headroom. Charge two KV token equivalents for each label. Each layer and KV head stores the mean key and three highest-norm keys per 64-token chunk. Copy old KV to host, compact resident KV and release the initial full cache. This needs enough memory to prefill the entire history first.

A resident-only message pass supplies post-RoPE queries. Estimate missing attention using the label logits and the exact visible denominator, including causal message masking. If the estimated share reaches the threshold, copy up to four ranked chunks and rerun the message at its original positions. Otherwise decode directly. The trial threshold 0.20 is arbitrary. The threshold curve replays the two greedy outcomes for each question and does not measure timings at every threshold.

On CUDA the host store is pinned. One batched transfer restores the selected chunks. Allocated bytes are measured before and after compaction and exclude allocator reservations. Transfer time covers the H2D copy alone. Prefill time includes probing, scoring, and any retrieval and message replay. Separate comparison passes also access host chunks. Use `--gate-only` for isolated measurements. CPU execution cannot establish GPU memory or transfer savings. Transient working tensors can exceed the nominal cache budget.

## Calibration example

```bash
python recall/recall.py --model "$MODEL" --locomo data/locomo10.json --fit results/scale.json --dev 0 --count 10
python recall/recall.py --model "$MODEL" --locomo data/locomo10.json --scale results/scale.json --dev 0 --out results/calibrated.json
python evaluate.py results/calibrated.json
```

The fit command uses calibration index 0, distinct from development index 0. It sums exact and estimated offloaded numerators for resident probe queries in log space. Only this fitting stage reads all offloaded keys for calibration. The independent oracle script recomputes full attention on CPU and writes a new report without modifying raw predictions. Pass the same dataset and development index used for generation.

## E3 chunk selection

[Results and examples](results/e3/README.md) · [Interactive comparison](results/e3/comparison.html) · [Reproduction steps](e3/README.md) · [Notebook](e3/kaggle/E3.ipynb)
