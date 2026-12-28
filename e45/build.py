from pathlib import Path
import json,nbformat as nb
base=Path(__file__).resolve().parent
old=base.parent/'e44/kaggle'
src=nb.read(old/'E44.ipynb',4).cells
setup=src[1].source.replace('/working/e44','/working/e45')
s=src[3].source
core=s[:s.index('def denominator')]+s[s.index('def forward'):s.index('def rank(')]
timing=src[6].source.split('def start_measure():',1)[1].split('def timed_decode')[0]
core+='\ndef start_measure():'+timing
data=src[4].source+'\n'+src[5].source.split('def field_mask')[0]
frozen={}
for r in json.loads((base.parent/'results/e44/rows.json').read_text()):
    if r['method'] not in ('hybrid','name_field'): continue
    ref=frozen.setdefault(r['id'],{k:r[k] for k in ('split','n','off','evidence','question','gold')})
    assert ref['n']==r['n'] and ref['off']==r['off'] and r['covered']
    ref[r['method']]=dict(chunks=r['chunks'],answer=r['answer32'])
assert len(frozen)==100
intro="""# E4.5 · Does retaining the full system message change the answer?

Choose **GPU T4 x2** and **Run All**. The notebook uses one GPU with Qwen3-4B in FP16 and thinking disabled. The only external input is the attached model. No earlier files or internet access are required.

For each of 100 E4.4 questions, replay the same four chunks with the original policy and again with the complete system message permanently visible. Compare name + field and hybrid. Keep the histories, questions, model, decoding limit and original token positions fixed. No new calibration is needed because the selections are frozen.

**The question is whether restoring the instruction improves exact match without reducing factual correctness.** E4.4 name + field returned the right value in 96/100 but matched the exact requested format in 0/100. Hybrid achieved 92/100 on both."""
notes="""## What changes

The original policy always keeps the first four tokens and the recent tail. The system message occupies positions 0–16, including its closing delimiter and newline. The pinned policy adds positions 4–16 only if missing. The original four chunks stay in place. No token is duplicated and the user message header is unchanged.

- **Name + field** gains 13 visible tokens. At FP16 these cost 1.83 MiB of history KV for Qwen3-4B.
- **Hybrid** already sees chunk 0. Its two passes are identical controls. Any difference needs investigation.
- The archived E4.4 answers and gold labels are used for checks and scoring only. The model receives cached KV, the question and the non-thinking assistant prefix.
- Full KV stays on the GPU for the paired replay. The added bytes describe extra visible context. No CPU transfer or physical eviction is measured."""
run="""import pandas as pd
from IPython.display import display
rows=[]
for split in ('original','fresh'):
    for i in range(50):
        rows.extend(evaluate(split,i))
        if i==0 or (i+1)%5==0:
            print(split,i+1,'of 50 | total responses',len(rows),flush=True)
            summary=save(rows)
    display(pd.DataFrame([s for s in summary if s['split']==split]))
assert len(rows)==400
print('Completed 400 responses. Download /kaggle/working/e45-results.zip')"""
read="""## Read the results

Compare baseline and pinned within each selector. Exact match requires the normalized requested value alone. The value score looks for one distinct matching color or four-digit code and can miss negations. Wins and losses count individual questions. Check for differences from E4.4 and any change in the hybrid control before interpreting gains.

Median decode time covers GPU cache assembly, question processing and generation with synchronization. It excludes prefill and selection. Shorter answers may decode faster. Timing order rotates across examples. The default output cap is 32 tokens. Each ZIP before 400 responses is a partial checkpoint."""
show="""summary_df=pd.DataFrame(summary)
display(summary_df[['split','method','n','baseline_exact32_pct','pinned_exact32_pct','exact_delta_pp','exact_wins','exact_losses',
                    'baseline_value32_pct','pinned_value32_pct','value_delta_pp','value_wins','value_losses']])
display(summary_df[['split','method','baseline_differences','changed_outputs','baseline_median_ms','pinned_median_ms',
                    'median_paired_ms_change','baseline_mean_tokens','pinned_mean_tokens','pinned_extra_kv_bytes']])
pairs_df=pd.DataFrame(paired(rows))
if not pairs_df.baseline_matches_e44.all(): print('Review baseline differences from E4.4 in pairs.csv.')
if not pairs_df.loc[pairs_df.method=='hybrid','same_tokens'].all(): print('Warning: hybrid control outputs changed.')
print('Examples and any factual losses')
examples=pd.concat([pairs_df[pairs_df.id.isin(['custom-0-0','custom-0-53'])],pairs_df[pairs_df.value_change<0].head(8)])
with pd.option_context('display.max_colwidth',150):
    display(examples[['question','gold','method','baseline','pinned','exact_change','value_change']])"""
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
cells=[md(intro),code(setup),md(notes),code(core),code(data),code('frozen='+repr(frozen)),code((base/'experiment.py').read_text()),
       md('## Run the paired experiment'),code(run),md(read),code(show)]
book=nb.v4.new_notebook(cells=cells)
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
script='\n\n'.join('# %%\n'+c.source for c in cells if c.cell_type=='code')
compile(script,'E45.py','exec')
(base/'E45.py').write_text(script)
nb.validate(book)
nb.write(book,base/'kaggle/E45.ipynb')
meta=json.loads((old/'kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-e45-system-retention',title='KV E45 System Retention',code_file='E45.ipynb')
(base/'kaggle/kernel-metadata.json').write_text(json.dumps(meta,indent=2))
