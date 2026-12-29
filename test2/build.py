import base64,gzip,json,sys,textwrap
from pathlib import Path
import nbformat as nb
here=Path(__file__).resolve().parent; root=here.parent
sys.path.insert(0,str(root/'q35'))
from data import locomo,synthetic
q35=lambda p:(root/'q35'/p).read_text()
r1=(root/'r1/study.py').read_text(); scoring=r1[:r1.index('def encode(')]
s=q35('study.py'); shared=s[:s.index('def run(')]+s[s.index('def usable('):s.index('def summarize(')]
setup=q35('setup.py').replace("/kaggle/working/q35'","/kaggle/working/test2'"); assert 'working/test2' in setup
old={}
for r in json.loads((root/'runs/test1-manual/rows.json').read_text()):
    if r['condition'] in ('full','removed','random','evidence'):
        old.setdefault(r['id'],{})[r['condition']]={k:r[k] for k in ('answer','score','chunks','visible_kv_mib')}
assert len(old)==150 and all(len(v)==4 for v in old.values())
blob=base64.b64encode(gzip.compress(json.dumps([synthetic()+locomo(),old],ensure_ascii=False).encode(),mtime=0)).decode()
data="import gzip,base64\nitems,earlier=json.loads(gzip.decompress(base64.b64decode('''\n"+'\n'.join(textwrap.wrap(blob,120))+"\n''')))\nprint(len(items),'histories',sum(len(i['qs']) for i in items),'questions')"
go="""import pandas as pd
rows,ranks=run2(items,earlier,save2)
assert len(rows)==150*(len(REUSED)+len(DECODE))+100*len(DATED)
print('Agreement with Test 1',drift(rows,earlier))
display(pd.DataFrame(summarize2(rows,ranks))); display(pd.DataFrame(compare2(rows))); display(pd.DataFrame(token_table(rows,ranks)))
print(json.dumps(verdict2(rows,ranks),indent=1))"""
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
book=nb.v4.new_notebook(cells=[md((here/'README.md').read_text()),code(setup),code(q35('prompt.py')),code(scoring),code(shared),
    code((here/'study.py').read_text()),code(data),code(go)])
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
for c in book.cells:
    if c.cell_type=='code': compile(c.source,'cell','exec')
nb.validate(book); nb.write(book,here/'kaggle/Test2.ipynb')
meta=json.loads((root/'q35/kaggle/kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-test2-label-selection',title='KV Test2 Label Selection',code_file='Test2.ipynb')
assert meta['is_private']; (here/'kaggle/kernel-metadata.json').write_text(json.dumps(meta,indent=2))
