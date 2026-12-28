from pathlib import Path
import json,nbformat as nb
base=Path(__file__).resolve().parent
old=base.parent/'e41/kaggle'
src=nb.read(old/'E41.ipynb',4).cells
prev=nb.read(base.parent/'e42/kaggle/E42.ipynb',4).cells
core=src[3].source.split('def fit_set(')[0].replace('E41_OUT','E43_OUT').replace('/working/e41','/working/e43')
fit=json.loads((base.parent/'results/e41/custom-fit.json').read_text())['log_scales']
scales='scale=torch.tensor('+repr([fit['M1'],fit['M2']])+',device=device,dtype=torch.float32)'
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
intro="""# E4.3 · Can project names guide automatic KV recall?

Choose **GPU T4 x2** and **Run All**. Uses one GPU, attached Qwen2.5-0.5B-Instruct and frozen E4.1 calibration factors. No downloads or prior results are required. Keep the notebook private.

Run the original 50 synthetic questions and 50 fresh questions separately. Fresh examples use unseen project names, repeated unrelated mentions, relocated facts, and paraphrases that retain the project name. Both sets use synthetic Park and Port projects with a code and color on one line. The matching rules assume three title-case words and a small vocabulary of field synonyms. This is a structured-text baseline. It does not establish performance on real conversations.

### Fixed budget of four chunks
- **M2** ranks removed chunks by calibrated attention labels. **Name** looks up three-word project names and prioritizes the latest matching lines. **Name_field** also requires matching code or color language. Both fill unused slots with recent chunks.
- **Hybrid** uses name and field matches first and fills with M2. These selectors use no annotated positions or reference answers. **Forced** uses known record locations plus M2 for diagnosis. **Full** and **never** use all and none of the removed chunks. Identical selections share a decode.
- Each index entry stores an eight-byte name hash, two chunk positions and one field mask byte. Index bytes cover packed entries or M2 label tensors only. Full KV stays available for scoring. This run measures neither live GPU savings nor transfer speed.
- **Covered** means all chunks overlapping the target record were selected. **Value** requires one distinct matching color or four-digit code. Check raw predictions for negation. **Exact** requires the normalized answer alone. Gains and losses use paired value scores versus M2. Each output is capped at 32 tokens."""
run="""import pandas as pd
from IPython.display import display
rows=[]
for split in ('original','fresh'):
    for i in range(50):
        rows.extend(evaluate(split,i))
        if (i+1)%10==0:
            print(split,i+1,'of 50')
            summary=save(rows)
    display(pd.DataFrame([s for s in summary if s['split']==split]))
assert len(rows)==700"""
view="""df=pd.DataFrame(rows)
display(df.groupby(['split','method','category']).value32.mean().mul(100).unstack())
for split in ('original','fresh'):
    part=df[df.split==split]
    failures=part[(part.method=='hybrid') & (part.value32==0)]
    ids=[part.id.iloc[0]]+failures.id.head(2).tolist()
    with pd.option_context('display.max_colwidth',120):
        display(part[part.id.isin(ids)][['question','gold','method','evidence','chunks','covered','answer32','value32']])
print('Download /kaggle/working/e43-results.zip')"""
book=nb.v4.new_notebook(cells=[md(intro),src[1],code(core),prev[3],code((base/'labels.py').read_text()),code(scales),code((base/'run.py').read_text()),md('## Run both splits · check for 50 questions in each table'),code(run),md('## Compare codes and colors and inspect failures'),code(view)])
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
for c in book.cells:
    if c.cell_type=='code': compile(c.source,'E43','exec')
nb.validate(book)
nb.write(book,base/'kaggle/E43.ipynb')
meta=json.loads((old/'kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-e43-entity-recall',title='KV E43 Entity Recall',code_file='E43.ipynb')
(base/'kaggle/kernel-metadata.json').write_text(json.dumps(meta,indent=2))
