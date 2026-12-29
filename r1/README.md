# R1 · Can Qwen3-4B answer LoCoMo with the full history?

This must be settled before comparing chunk selectors. If full history cannot answer, a selector comparison on LoCoMo tells us little.

- **Data:** the same 100 development questions as E4, from three conversations. Test conversations are not used. This notebook contains LoCoMo text, so keep it private.
- **Full:** whole conversation, with a short-answer prompt. The same prompt is used in all three conditions.
- **Evidence:** only the turns LoCoMo marks as evidence. Shows what the model can do when nothing needs finding.
- **None:** no conversation. Shows what can be guessed.
- **Scoring:** follows LoCoMo's category rules with stemmed word F1. Adversarial questions count as correct when the model declines. We do not use the official category-specific prompts, so scores are not comparable with published ones.
- **Limit:** 64 tokens. Photos are omitted, so some questions may be unanswerable.

**Rule fixed before running:** LoCoMo is usable for comparing selectors if full history beats no history by at least 20 points on answerable questions, with a 95% interval above 10. The bootstrap treats questions as independent although they share three conversations, so the interval is optimistic.
