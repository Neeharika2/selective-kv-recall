from pathlib import Path
import json,nbformat as nb
base=Path(__file__).resolve().parent
old=base.parent/'e4/kaggle'
dest=base/'kaggle'
src=nb.read(old/'E4.ipynb',4).cells
core=src[3].source
core=core[:core.index('def evaluate(')]+core[core.index('def run_set('):]
core=core.replace('if q[\'limit\']==8:',"if q['id'].startswith('custom-'):")
core=core.replace("return [tok.decode(v).strip().lower().rstrip('.') for v in outputs]", """return [dict(tokens=v,raw=tok.decode(v),stop='special_token' if i in done else 'limit')
            for i,v in enumerate(outputs)]""")
core=core.replace("short=generate(brief,brief[0][0].size(2),0,[q],[[]])[0]", "short=grade(generate(brief,brief[0][0].size(2),0,[dict(q,limit=32)],[[]])[0],q)['answer8']")
core=core.replace("root = Path('/kaggle/working/e4-results')","root = Path(os.environ.get('E41_OUT','/kaggle/working/e41'))")
assert 'return [dict(tokens' in core and 'short=grade' in core
md=nb.v4.new_markdown_cell
code=nb.v4.new_code_cell
intro="""# E4.1 · Does the answer arrive after token eight?

Select **GPU T4 x2** and **Run All**. One T4 is used. The private notebook includes the E4 LoCoMo split and synthetic generator. Only the attached Qwen2.5-0.5B-Instruct weights are required. No prior results or internet are needed. Keep this notebook private.

The synthetic experiment runs first. Both sections print their results and refresh **e41-results.zip** in Output. Each JSON preserves the complete coverage curves, raw answers and token IDs. The CSVs contain summary results and per-question answers."""
notes="""## How to read the results

- Same E4 prompts, calibration split and 64-token chunks. Compare forced recall of four and eight chunks with full history and no recall. M2 uses a mean key and three high-norm keys, before and after calibration. M6 uses all keys with resident queries. Oracle ranks by true full-context attention. Recent picks the newest removed chunks.
- **mass4 / mass8** show mean percentages of missing attention recovered. **k50_mean_curve** is the smallest fixed chunk budget that reaches 50% on average. **median_question_k50** is the median of each question's required budget. Larger budgets use attention scores only. E4's original four-chunk criterion stays unchanged.
- **exact8 / exact32** compare the normalized response to the reference. **value8 / value32** check for exactly one distinct known badge color or four-digit code matching the reference. This heuristic can misread negations. Review raw outputs before claiming correctness. Both lengths come from the same greedy decode. **limit** measures reaching the cap, which alone cannot prove truncation. Record hits count the start of the fact.
- LoCoMo keeps E4's 20-token limit and exploratory word-overlap F1 on a 0–100 scale. No test data are used. Development questions share histories.
- **gate** replays a fixed 20% threshold. Helped and hurt compare forced recall with no recall. AUC tests whether estimated missing attention predicts improvement. Blank AUC indicates only one outcome class. Full KV remains available for diagnosis. No GPU memory savings or transfer timings are measured."""
custom="""custom_cal=[custom(1,i) for i in range(25)]
custom_dev=[custom(0,i) for i in range(50)]
custom_rows=run_set('custom',custom_cal,custom_dev)
assert len(custom_rows)==50
print('Short-context exact matches at eight tokens',sum(r['short_ok'] for r in custom_rows),'of 50')
custom_table=finish('custom',custom_rows)"""
loco="""loco_rows=run_set('locomo',locomo[:2],locomo[2:])
assert len(loco_rows)==100
loco_table=finish('locomo',loco_rows)"""
book=nb.v4.new_notebook(cells=[md(intro),src[1],md(notes),code(core),src[5],code((base/'experiment.py').read_text()),md('## 1 · Returning topics · 25 calibration and 50 evaluation histories'),code(custom),src[6],src[7],md('## 2 · LoCoMo · 435 calibration and 100 evaluation questions'),code(loco)])
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
for c in book.cells:
    if c.cell_type=='code': compile(c.source,'E41','exec')
nb.validate(book)
nb.write(book,dest/'E41.ipynb')
meta=json.loads((old/'kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-e41-recall-audit',title='KV E41 Recall Audit',code_file='E41.ipynb')
(dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
