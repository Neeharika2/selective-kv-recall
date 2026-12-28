# E4.1 · Recall audit

Follow the [local build steps](../RUN.md) and open `kaggle/E41.ipynb` privately on Kaggle with GPU T4 x2 and Qwen2.5-0.5B-Instruct attached. Choose Run All. No E4 archive is required. The notebook refits E4 calibration and reuses the same development splits and prompts. Synthetic answers use 32 tokens with a paired eight-token prefix. LoCoMo keeps 20 tokens.

Read the tables in order.

1. Compare **mass4** and **mass8** to oracle. **k50_mean_curve** gives the smallest common budget that reaches 50% mean coverage. **median_question_k50** summarizes the separate budgets required per question. Both are offline diagnostics.
2. Check full history first. Compare **exact8**, **exact32**, **value8** and **value32**. Inspect the raw answers when the unique-value heuristic succeeds and exact match fails. It cannot detect all incorrect statements. The **limit** columns count outputs reaching the cap, including potentially complete ones.
3. Compare four and eight chunks for M2_cal against never, recent, M6 and oracle. Look at newly recovered answers, lost answers, evidence starts and LoCoMo word F1 separately. A high attention coverage score does not guarantee useful recall.
4. Check **helped**, **hurt**, benefit AUC and replayed quality at the fixed 20% threshold. These are exploratory development measurements. Leave E4's original four-chunk target and E5 decision unchanged pending review.

The notebook refreshes /kaggle/working/e41-results.zip after each section. It includes per-question JSON, a summary CSV, an answer CSV and fitted calibration scales per completed dataset. Keep the archive private.

Run build.py with nbformat to regenerate the notebook from the local E4 source. Set E4_MODEL to the local Qwen weights directory and run smoke.py with the project Python environment to check inference on a shortened artificial history. The smoke test does not measure benchmark performance.
