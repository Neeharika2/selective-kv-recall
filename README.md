# Selective KV recall

Can a language model answer a question about an old conversation turn while keeping only a small part of its KV cache active?

**Latest work:** [Tests 1 to 10 on Qwen3.5-4B](TESTS.md). The text below describes the earlier pilots.

**Pilot status, 28 December 2026.** Keep the implementation and rerun the main comparison under controlled conditions. The original attention trigger has not passed the first research gate. Text-guided selection is a promising separate experiment.

- [Step-by-step experiment index with scripts and results](STEPS.md)
- [Research audit and decisions](ANALYSIS.md)
- [Reproduction and verification](RUN.md)
- [Historical notes](docs/journey.md)

## Three findings

1. An early Tesla T4 prototype copied 51.75 MiB of old KV to CPU memory. A forced 3 MiB return copy averaged 0.299 ms. The automatic gate fired on zero of ten prompts.
2. On the 100 Qwen3-4B development questions, hybrid and full context each returned 92 correct values. Hybrid won four pairs and lost four. The paired 95% bootstrap interval for the difference spans −6 to +6 percentage points. Equivalence remains open.
3. The lightweight name + field index returned 96 correct values, but no answers followed the value-only format. Its selected cache omitted the formatting instruction. E4.5 isolates this issue.

The later GPU notebooks keep full KV for reference. Their visible context sizes cannot establish physical GPU memory savings. All synthetic questions seen so far are development data. No final benchmark claim is made.

[Paired comparisons](results/paired_comparisons.csv) · [New BM25 coverage check](results/bm25_coverage.csv) · [E4.5 notebook](e45/kaggle/E45.ipynb)
