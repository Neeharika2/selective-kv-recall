from pathlib import Path
import json, nbformat as nb, base64, gzip, hashlib, textwrap
from data import locomo_source
base=Path(__file__).resolve().parent
dest=base/'kaggle'
meta=json.loads((base.parent/'e32/kaggle/kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-e4-missing-attention',title='KV E4 Missing Attention',code_file='E4.ipynb')
(dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
md=nb.v4.new_markdown_cell
code=nb.v4.new_code_cell
intro="""# E4 · Can we estimate how much attention is missing?

Select **GPU T4 x2** and choose **Run All**. This notebook uses one GPU and the attached Qwen2.5-0.5B-Instruct model. Internet is unnecessary. Each dataset produces a checkpoint. Download **e4-results.zip** from Output after the final cell.

The main comparison is **M2_raw versus M2_cal**. The desired changes are lower absolute error, stronger correlation with full-history attention and better retrieval of the missing mass. The 20% trigger rate is a diagnostic replay. No threshold is tuned here.

| Dataset | Fit | Evaluate |
|---|---|---|
| LoCoMo | 435 questions across conv-48 and conv-49 | 100 category-stratified questions from conv-30, conv-44 and conv-42 |
| Synthetic returning topics | 25 histories, seed 1 | 50 new histories, seed 0 |

The private notebook includes a compressed text-only subset of [LoCoMo](https://github.com/snap-research/locomo/blob/main/data/locomo10.json). Calibration uses no answers. No test conversations are included. The seed-0 shuffled split follows the previous pilot. Keep this notebook private. For the custom task the model must recall one of two early project facts after at least half the conversation has passed. Later projects share similar names and codes."""
notes="""## What is measured

- **M1** stores the mean key. **M2** adds three high-norm keys per layer and KV head. Fit one factor per layer and KV head separately for each dataset and representation. The numerator sums exact unnormalized offloaded attention using resident queries. The denominator sums its label approximation. Use log space for both sums. Freeze before evaluation.
- **M5** changes only M2 ranking by scoring capitalized name-like words after the first word, with an all-token fallback. Its gate uses M2's estimate. **M6** uses exact keys and resident queries. **Oracle** uses exact keys and full-history queries. These isolate label and query error.
- **Mass@4** is the share of actual missing attention captured by four retrieved chunks. Spearman measures whether the estimates order questions correctly. MAE is the average absolute difference from the actual missing share. The H2 screen requires mass@4 ≥ 50%, at least twice recency and Spearman ≥ 0.60 on each dataset. Compare calibrated M2 and M1 for the two-point landmark improvement target.
- **Benefit AUC** asks whether higher scores predict a better answer after forced recall than after no recall. A value near 0.5 indicates little separation. An empty AUC means only one class occurred. Repeated questions from a single history are correlated.
- **Quality** is exact match on synthetic questions and exploratory word-overlap F1 for LoCoMo with unknown as the adversarial reference. These are pilot prompts and scoring, not the official benchmark evaluator. Each dataset has its own score. The original test split stays untouched.
- **Limits.** Full KV stays available for reference scoring. No GPU savings or transfer timings are inferred. M17 is excluded because its first stage must read original keys before reranking. This small-model diagnostic alone cannot pass the full protocol. The custom data include a short-context answer check, and all examples remain logged. The filtered table is a sensitivity analysis. Human review of generated histories is pending."""
payload=json.dumps(locomo_source(base.parent/'data/locomo10.json'),ensure_ascii=False).encode()
digest=hashlib.sha256(payload).hexdigest()
encoded=base64.b64encode(gzip.compress(payload,mtime=0)).decode()
embed="""# Offline data only. No setup edits required.
import gzip,base64
blob=gzip.decompress(base64.b64decode('''
"""+'\n'.join(textwrap.wrap(encoded,120))+"""'''))
assert hashlib.sha256(blob).hexdigest()==""" +repr(digest)+"""
locomo=json.loads(blob)
assert [sum(len(r['qs']) for r in split) for split in (locomo[:2],locomo[2:])]==[435,100]
print('Verified LoCoMo data',[(r['id'],len(r['qs'])) for r in locomo])"""
start="""import torch
if not torch.cuda.is_available():
    raise RuntimeError('Select GPU T4 x2 under Settings > Accelerator and restart the session.')
print('GPU',torch.cuda.get_device_name(0))"""
run="""import pandas as pd, shutil
from IPython.display import display
def finish(name,rows):
    metrics=analyze(name,rows,root)
    table=pd.DataFrame(metrics)
    print(name, '· fractions on a 0 to 1 scale')
    display(table[table.scope=='all'][['method','n','true_mean','est_mean','mae','bias','spearman','mass4','vs_recent','quality','helped','hurt','benefit_auc','trigger_at_020']].round(4))
    print('Diagnostic criteria for calibrated M2')
    display(table[table.method=='M2_cal'][['scope','n','mass4','vs_recent','spearman','H2_screen']])
    plot_estimates(rows,name,root)
    print('Saved',shutil.make_archive(str(root.parent/'e4-results'),'zip',root))
    return metrics

loco_rows=run_set('locomo',locomo[:2],locomo[2:])
loco_stats=finish('locomo',loco_rows)"""
customrun="""custom_cal=[custom(1,i) for i in range(25)]
custom_dev=[custom(0,i) for i in range(50)]
(root/'custom-review.json').write_text(json.dumps(custom_dev[:10],indent=2))
custom_rows=run_set('custom',custom_cal,custom_dev)
print('Short context correct',sum(r['short_ok'] for r in custom_rows),'of 50')
custom_stats=finish('custom',custom_rows)"""
end="""combined=loco_stats+custom_stats
write_csv(root/'comparison.csv',combined)
for ds,rs in [('locomo',loco_rows),('custom',custom_rows)]:
    assert len(rs)==(100 if ds=='locomo' else 50)
    view={r['method']:r for r in combined if r['scope']=='all' and r['dataset']==ds}
    raw,cal=view['M2_raw'],view['M2_cal']
    print(ds,'| MAE change (negative is better)',round(cal['mae']-raw['mae'],4),
          '| calibrated landmark mass gain (points)',round(100*(cal['mass4']-view['M1_cal']['mass4']),2))
    print('Example',rs[0]['question'],'| reference',rs[0]['gold'])
    display(pd.DataFrame(rs[0]['methods']).T.loc[['never','M2_raw','M2_cal','M5_cal','M6','oracle','full'],['estimate','top','answer','quality']])
print('Download',shutil.make_archive(str(root.parent/'e4-results'),'zip',root))"""
core=(base/'core.py').read_text().replace("root = Path(os.environ.get('E4_OUT','.'))","root = Path('/kaggle/working/e4-results')")
cells=[md(intro),code(start),md(notes),code(core),code((base/'metrics.py').read_text()),code((base/'data.py').read_text().split('def custom')[0].split('def locomo_source')[0]+'def custom'+(base/'data.py').read_text().split('def custom')[1]),md('## Embedded LoCoMo split\nThe following cell decodes the offline records and checks their checksum.'),code(embed),md('## Fit and evaluate LoCoMo'),code(run),md('## Fit and evaluate returning topics'),code(customrun),md('## Compare calibration and download the results'),code(end)]
cells[7].metadata['jupyter']={'source_hidden':True}
book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
for cell in cells:
 if cell.cell_type=='code': compile(cell.source,'E4','exec')
nb.validate(book)
nb.write(book,dest/'E4.ipynb')
(base/'README.md').write_text(intro+'\n\n'+notes+'\n')
exec(embed)
