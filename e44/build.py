import nbformat as nb,json,csv
from pathlib import Path
base=Path(__file__).resolve().parent
src=nb.read(base.parent/'e43/kaggle/E43.ipynb',4).cells
read=lambda name:(base/(name+'.py')).read_text()
s=src[2].source
core=s[s.index('C,S,W,K='):s.index('def rank(')]+read('rank')+'\n'+s[s.index('def generate('):s.index('def prepare(')]+s[s.index('def banks_for('):]
core=core.replace('ids=state.logits[:,-1].argmax(-1,keepdim=True)',"""logits=state.logits[:,-1]
        if not torch.isfinite(logits).all(): raise FloatingPointError('Nonfinite Qwen3 logits')
        ids=logits.argmax(-1,keepdim=True)""")
s=src[6].source.split('def save(')[0]
s=s.replace("    prefix=prefill", "    check_prompt(rec)\n    start=start_measure()\n    prefix=prefill")
s=s.replace("    banks,off=banks_for", """    prefill_ms,prefill_peak=finish_measure(start)
    kv_bytes=sum(t.numel()*t.element_size() for pair in prefix for t in pair)
    start=start_measure()
    banks,off=banks_for""")
s=s.replace("scale=scale)['M2_cal']", "scale=scale)")
s=s.replace('    # Only the diagnostic', '''    selection_ms,selection_peak=finish_measure(start)
    del banks
    # Only the diagnostic''')
s=s[:s.index('    results={}')]+"""    # One timed decode per unique selection, preserving the same order as E4.3.
    results={g:timed_decode(prefix,n,off,q,g) for g in dict.fromkeys(choices.values())}
"""+s[s.index('    costs='):]
s=s.replace('removed_kv_bytes=removed_bytes,','''removed_kv_bytes=removed_bytes,prefill_ms=prefill_ms,prefill_peak_mib=prefill_peak,
            selection_ms=selection_ms,selection_peak_mib=selection_peak,full_kv_mib=kv_bytes/2**20,
            visible_kv_mib=kv_bytes*(n-C*(off-len(group)))/n/2**20,''')
baseline={'original':{},'fresh':{}}
for r in csv.DictReader((base.parent/'results/e43/summary.csv').open()):
    baseline[r['split']][r['method']]=float(r['value_pct'])
intro="""# E4.4 · Qwen3-4B selective KV recall

Choose **GPU T4 x2** then **Run All**. One GPU runs FP16 inference. The only input is the attached **Qwen 3 / Transformers / 4b / 1**. No internet or previous archives are required. Stop any other notebook using the same GPU session first if memory is limited.

The notebook keeps E4.3's 50 original and 50 fresh synthetic questions, 64-token chunks, four-chunk budget and 32-token greedy decoding. It uses Qwen3's non-thinking chat template, post-normalization queries and its own calibration. This compares model families. Architecture, tokenizer and prompt formatting can also affect results.

Each section prints a table. Wait for **700 rows** before downloading **e44-results.zip**. Earlier ZIPs are partial checkpoints."""
methods="""## Reading the comparison

**M2** uses calibrated attention labels. **Name** matches project names. **Name_field** also checks color or code terms. Both fill unused slots with recent chunks. **Hybrid** fills with M2. **Forced** uses known record locations for diagnosis. **Never** keeps only resident context. **Full** keeps all history.

- **value_pct** measures a single matching known color or four-digit code. This heuristic can miss negation. **exact_pct** requires only the normalized reference. **covered_pct** requires the entire record. **delta_pp** compares value scores with E4.3 in percentage points.
- **decode_ms** includes cache assembly, question processing and generation for one selection, with CUDA synchronization. Identical selections reuse one measurement. **prefill_ms** and **selection_ms** are shared per history. Selection includes building and scoring all indexes. Timings include instrumentation and first-use effects.
- **decode_peak_mib** measures peak PyTorch allocation with full KV retained. **visible_kv_mib** estimates history KV bytes exposed to a question. No CPU offload is performed. This run cannot establish physical offload savings. E4.3 has no matching latency baseline."""
cal="""cal=[custom(1,i) for i in range(25)]
assert len({r['id'] for r in cal})==25
scale=fit_set(cal)
print('Calibrated layers × KV heads',tuple(scale.shape))"""
run="""import pandas as pd
from IPython.display import display
rows=[]
for split in ('original','fresh'):
    for i in range(50):
        rows.extend(evaluate(split,i))
        if i==0 or (i+1)%5==0:
            print(split,i+1,'of 50 | total rows',len(rows),flush=True)
            summary=save(rows)
    table=pd.DataFrame([s for s in summary if s['split']==split])
    display(table[['method','n','covered_pct','exact_pct','value_pct','e43_pct','delta_pp','cap_pct']])
    display(table[['method','mean_decode_ms','mean_tokens','max_decode_peak_mib','full_kv_mib','visible_kv_mib']])
assert len(rows)==700"""
view=src[10].source.replace('e43-results','e44-results')
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
book=nb.v4.new_notebook(cells=[md(intro),code(read('setup')),md(methods),code(read('prompt')+'\n'+core),src[3],src[4],
    code('baseline='+repr(baseline)+'\n'+read('timing')+'\n'+s+'\n'+read('save')),
    md('## Fit M2 on 25 separate histories'),code(cal),md('## Run original and fresh questions'),code(run),
    md('## Inspect examples and failures'),code(view)])
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
for c in book.cells:
    if c.cell_type=='code':compile(c.source,'E44','exec')
nb.validate(book)
nb.write(book,base/'kaggle/E44.ipynb')
meta=json.loads((base.parent/'e43/kaggle/kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-e44-qwen3-recall',title='KV E44 Qwen3 Recall',code_file='E44.ipynb',model_sources=['qwen-lm/qwen-3/Transformers/4b/1'])
(base/'kaggle/kernel-metadata.json').write_text(json.dumps(meta,indent=2))
