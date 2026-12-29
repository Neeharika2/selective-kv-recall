import base64,gzip,importlib.util,json,textwrap
from pathlib import Path
import nbformat as nb
here=Path(__file__).resolve().parent; root=here.parent
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
items=module('new',root/'test3/data.py').spread()+module('old',root/'q35/data.py').locomo()
q35=lambda p:(root/'q35'/p).read_text()
r1=(root/'r1/study.py').read_text(); s=q35('study.py'); t2=(root/'test2/study.py').read_text()
shared=('import math\nfrom statistics import median\n'+s[:s.index('def run(')]+s[s.index('def usable('):s.index('def summarize(')]
        +'\n'+t2[t2.index('def bm25('):t2.index('def date_tokens(')])
setup=q35('setup.py').replace("/kaggle/working/q35'","/kaggle/working/test4'"); assert 'working/test4' in setup
names=dict(full='full',removed='removed',bm25='kv_search',evidence='kv_correct'); old={}
for r in json.loads((root/'runs/test3-manual/rows.json').read_text()):
    if r['condition'] in names: old.setdefault(r['id'],{})[names[r['condition']]]={k:r[k] for k in ('answer','score','chunks')}
assert len(old)==160 and all(len(v)==4 for v in old.values())
blob=base64.b64encode(gzip.compress(json.dumps([items,old],ensure_ascii=False).encode(),mtime=0)).decode()
data="import gzip,base64\nitems,earlier=json.loads(gzip.decompress(base64.b64decode('''\n"+'\n'.join(textwrap.wrap(blob,120))+"\n''')))\nprint(len(items),'histories',sum(len(i['qs']) for i in items),'questions')"
go="""import pandas as pd
rows,memory=run4(items,earlier,save4)
assert len(rows)==160*(2+len(METHODS)*len(PICKS))+90
print('Same answers as Test 3',drift4(rows,earlier))
display(pd.DataFrame(summarize4(rows))); display(pd.DataFrame(compare4(rows)))
display(pd.DataFrame(memory).groupby('task').mean(numeric_only=True).round(2))
print(json.dumps(verdict4(rows),indent=1))"""
link="""import os
from IPython.display import FileLink
os.chdir('/kaggle/working')
print('Finished. Download this file before closing:',os.path.getsize('test4.zip'),'bytes')
FileLink('test4.zip')"""
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
book=nb.v4.new_notebook(cells=[md((here/'README.md').read_text()),code(setup),code(q35('prompt.py')),code(r1[:r1.index('def encode(')]),
    code(shared),code((here/'study.py').read_text()),code(data),code(go),code(link)])
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
for c in book.cells:
    if c.cell_type=='code': compile(c.source,'cell','exec')
nb.validate(book); nb.write(book,here/'kaggle/Test4.ipynb')
meta=json.loads((root/'q35/kaggle/kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-test4-kv-vs-rag',title='KV Test4 KV vs RAG',code_file='Test4.ipynb')
assert meta['is_private']; (here/'kaggle/kernel-metadata.json').write_text(json.dumps(meta,indent=2))
