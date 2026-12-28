from pathlib import Path
import nbformat as nb,json
base=Path(__file__).resolve().parent
dest=base/'kaggle'
meta=json.loads((base.parent/'e31/kaggle/kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-e32-memory-vs-recall',title='KV E32 Memory vs Recall',code_file='E32.ipynb')
(dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
md=nb.v4.new_markdown_cell
code=nb.v4.new_code_cell
intro="""# E3.2 · Can a small index match exact-key retrieval?
With **GPU T4 x2** selected, click **Run All**. One GPU is used. The attached Qwen2.5-0.5B-Instruct model runs offline. Download **e32-results.zip** from Output after completion.

This notebook reuses the E3.1 tasks and the same seeds 101, 202 and 303. Each history has 40 old-only, 30 recent-only, 20 two-colour and 10 copy questions. They are correlated synthetic examples. This is a paired comparison on development data.

**Primary comparison.** Among selectors using less than 10% of the original offloaded FP16 KV bytes, compare evidence hits out of 180 with M6. Also inspect accuracy on 120 old-only questions, the number of identical chunk choices and gains and losses against M6. No equivalence cutoff is assumed. Every retrieval method returns four chunks. There is no trigger.

**Memory accounting.** The index column measures the bytes of one standalone representation for the 76 offloaded chunks, including FP16 scales, dimension IDs or selected head IDs. The reference is the same chunks' uncompressed FP16 keys plus values. Resident KV, restored KV, model weights, allocator overhead, dequantization buffers and other scratch space are excluded. All representations and the full history coexist for comparison. This experiment cannot demonstrate a reduction in peak GPU memory or latency."""
methods="""## Selection methods

| Method | What changes relative to M6 |
|---|---|
| M6 | All FP16 keys with queries computed from retained context |
| M13 | Signed 8-bit keys, one scale per token and KV head per layer |
| M14 | Two signed 4-bit codes per byte with the same scale granularity |
| M15 | Keep 12 of 64 coordinates with greatest historical variance per layer and KV head |
| M16 | Retain exact keys for 9 of 48 layer and KV-head pairs. Rank by between-chunk mean variance divided by total variance. Include associated query heads |
| M17 | M5 selects eight candidates. Recompute their scores with original keys, approximate the rest with labels in the denominator, then take four from the shortlist |
| M18 | Keep 32 high-variance coordinates and apply packed 4-bit quantization |
| Controls | M2 mean plus three high-norm keys, M5 name-focused M2, oracle with full-context queries, recent, random, never and full |

Coordinate projections retain the original 1/√64 scale. M17 uses question-template name spans in its first stage. Its eight exact-key reads are shown separately and must be available from the original KV store. They are simulated in-place, with no transfer timing. All answers use original keys and values after ranking.

## Reading the tables

Evidence hits count the chunk where the old record starts. Whole-record coverage counts every touched chunk. Overlap is the percentage of four returned chunks shared with M6. A high overlap can reproduce M6's errors. Exact accuracy lowercases and removes terminal periods. The ordered-word check additionally ignores punctuation. The last table shows evidence hit rates for each seed."""
start="""import torch
if not torch.cuda.is_available():
    raise RuntimeError('Select GPU T4 x2 in Settings > Accelerator and restart the session.')
print(torch.cuda.get_device_name(0))"""
run="""reports=[]
for seed in SEEDS:
    reports.append(run(seed))
    print('Finished',seed,flush=True)"""
end="""import pandas as pd
from IPython.display import display
summary=summarize(reports,root)
archive=shutil.make_archive(str(root.parent/'e32-results'),'zip',root)
print('Download',archive)
df=pd.DataFrame(summary)
pooled=df[df.seed=='pooled']
overall=pooled[pooled.group=='all'].copy()
overall['old_only_pct']=overall.method.map(pooled[pooled.group=='old'].set_index('method').exact_pct)
cols=['method','index_pct','hits','evidence_pct','evidence_delta_vs_M6','old_only_pct','correct','exact_pct','overlap_M6_pct']
print('Below 10% index budget, ranked by evidence hits, then smaller index')
display(overall[overall.index_pct<10].sort_values(['hits','index_pct'],ascending=[False,True])[cols])
print('All methods with M6 as the reference')
display(overall[cols+['gains_vs_M6','losses_vs_M6','shortlist_hit_pct','shortlist_read_bytes']])
print('Exact accuracy by task')
display(pooled.pivot(index='method',columns='group',values='exact_pct'))
print('Evidence hit rate per history')
display(df[(df.seed!='pooled') & (df.group=='all')].pivot(index='method',columns='seed',values='evidence_pct'))
print('Example selections from seed 101')
examples=pd.read_csv(root/'examples.csv',keep_default_na=False)
display(examples.head(14))"""
source=(base/'study.py').read_text().replace("root = Path(os.environ.get('E32_OUT','.'))","root = Path('/kaggle/working/e32-results')")
cells=[md(intro),code(start),md(methods),code(source),code((base/'summary.py').read_text()),md('## Evaluate all histories'),code(run),code(end)]
book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
for cell in cells:
 if cell.cell_type=='code': compile(cell.source,'E32','exec')
nb.validate(book)
nb.write(book,dest/'E32.ipynb')
(base/'README.md').write_text(intro+'\n\n'+methods+'\n')
