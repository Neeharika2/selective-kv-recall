import base64,gzip,json,textwrap
from pathlib import Path
import nbformat as nb
from data import load
here=Path(__file__).resolve().parent; root=here.parent
setup=(root/'e44/setup.py').read_text().replace('/working/e44','/working/r1')
assert "Path('/kaggle/working/r1')" in setup
tmpl="""marker='R1_USER'
suffix=tok.apply_chat_template([{'role':'user','content':marker}],tokenize=False,
    add_generation_prompt=True,enable_thinking=False).split(marker,1)[1]
assert '</think>' in suffix"""
blob=base64.b64encode(gzip.compress(json.dumps(load(),ensure_ascii=False).encode(),mtime=0)).decode()
data="import gzip,base64\nconvs=json.loads(gzip.decompress(base64.b64decode('''\n"+'\n'.join(textwrap.wrap(blob,120))+"\n''')))\nprint([(c['id'],len(c['qs'])) for c in convs])"
go="""import pandas as pd
rows=run(convs,save)
assert sum(r['context']=='full' for r in rows)==100
display(pd.DataFrame(summarize(rows)))
print(json.dumps(decision(rows),indent=1))"""
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
book=nb.v4.new_notebook(cells=[md((here/'README.md').read_text()),code(setup),code(tmpl),code((here/'study.py').read_text()),code(data),code(go)])
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
for c in book.cells:
    if c.cell_type=='code': compile(c.source,'cell','exec')
nb.validate(book); nb.write(book,here/'kaggle/R1.ipynb')
meta=json.loads((root/'e44/kaggle/kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-r1-locomo-full-history',title='KV R1 LoCoMo Full History',code_file='R1.ipynb')
assert meta['is_private'] and not meta['enable_internet']
(here/'kaggle/kernel-metadata.json').write_text(json.dumps(meta,indent=2))
