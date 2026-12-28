import nbformat as nb,json
from pathlib import Path
base=Path(__file__).resolve().parent
prev=base.parent/'e41/kaggle'
src=nb.read(prev/'E41.ipynb',4).cells
refs=[]
for r in json.loads((base.parent/'results/e41/custom.json').read_text()):
    refs.append(dict(id=r['id'],n=r['n'],off=r['off'],gold=r['gold'],evidence=r['evidence'],
        top=r['ranks']['M2_cal']['top'],prior={m:r['answers'][m]['answer32'] for m in ['full','never','M2_cal4','M2_cal8']}))
    refs[-1]['prior']={k.replace('M2_cal','M2'):v for k,v in refs[-1]['prior'].items()}
assert len(refs)==50
core=src[3].source.replace('E41_OUT','E42_OUT').replace('/working/e41','/working/e42')
core=core[:core.index('def denominator')]+core[core.index('def forward'):core.index('def rank')]+core[core.index('def generate'):core.index('def banks_for')]
grade=src[5].source.split('def coverage')[0].replace("result['quality']=result['exact32'] if custom_task else quality(text,q)","assert custom_task").replace('from scipy.stats import rankdata','').replace('import numpy as np','')
data="def custom("+src[4].source.split("def custom(")[1]
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
intro="""# E4.2 · Can the model use a retrieved fact?

Select **GPU T4 x2** and **Run All**. This private notebook uses one T4 and the attached Qwen2.5-0.5B-Instruct weights. All 50 synthetic histories are regenerated. The E4.1 calibrated M2 rankings, cache boundaries and baseline answers are embedded for a paired comparison. No E4.1 upload or internet is needed.

**M2** replays the original top chunks. **Forced** inserts every chunk overlapping the known record and drops the lowest-ranked unrelated chunks. **Control** replaces those same dropped chunks with an equal number of randomly selected unrelated chunks. Budgets stay at four or eight. The model sees the same question and original token positions. No answer text is added to the prompt. This intervention uses known locations for diagnosis only.

**Full** and **never** provide reference answers with all or none of the removed chunks. Their budget column is blank. **Covered** counts complete records. **Value** checks for one distinct matching color or four-digit code. Review raw text for negations. **Exact** requires the normalized answer alone. Wins and losses count paired changes in value detection. Prior differences compare repeated baseline responses against E4.1. No GPU transfer savings are measured."""
run="""rows=[]
for index in range(50):
    rows.extend(evaluate_one(index))
    if (index+1)%5==0:
        print('Completed',index+1,'of 50',flush=True)
        summary=save(rows)
assert len(rows)==400"""
view="""import pandas as pd
from IPython.display import display
df=pd.DataFrame(rows)
display(pd.DataFrame(summary).round(2))
display(df.groupby(['method','k','category']).value32.mean().mul(100).unstack())
print('Sage Lake Park and first changed answer at each budget')
ids=[rows[0]['id']]
for k in [4,8]:
    pivot=df[df.k==k].pivot(index='id',columns='method',values='value32')
    ids.extend(pivot.index[pivot.forced!=pivot.M2][:1])
with pd.option_context('display.max_colwidth',120):
    display(df[df.id.isin(ids)][['question','gold','method','k','evidence','covered','answer32','value32']])
print('Download /kaggle/working/e42-results.zip')"""
book=nb.v4.new_notebook(cells=[md(intro),src[1],code(core),code(data+ '\n'+grade),code('references='+repr(refs)),code((base/'audit.py').read_text()),md('## Run the paired experiment'),code(run),md('## Compare answers and evidence coverage'),code(view)])
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
for c in book.cells:
    if c.cell_type=='code':compile(c.source,'E42','exec')
nb.validate(book)
nb.write(book,base/'kaggle/E42.ipynb')
meta=json.loads((prev/'kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-e42-evidence-recall',title='KV E42 Evidence Recall',code_file='E42.ipynb')
(base/'kaggle/kernel-metadata.json').write_text(json.dumps(meta,indent=2))
