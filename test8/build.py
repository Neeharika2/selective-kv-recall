import base64,gzip,importlib.util,json,textwrap
from pathlib import Path
import nbformat as nb
here=Path(__file__).resolve().parent; root=here.parent
s=importlib.util.spec_from_file_location('d8',here/'data.py'); d=importlib.util.module_from_spec(s); s.loader.exec_module(d)
q35=lambda p:(root/'q35'/p).read_text()
r1=(root/'r1/study.py').read_text(); t=q35('study.py'); src=lambda n:(root/n/'study.py').read_text(); t2,t4,t5=src('test2'),src('test4'),src('test5')
shared='import gc,math\nfrom statistics import median\n'+t[:t.index('def run(')]+t2[t2.index('def bm25('):t2.index('def date_tokens(')]
t6=src('test6'); old=t4[t4.index('INTRO='):t4.index('def used(')]+'\n'+t6[t6.index('first_ids='):t6.index('def supported(')]
t7=src('test7'); old+='\n'+t7[:t7.index('CONDITIONS=')]+t7[t7.index('def chunk_dates('):t7.index('def run7(')]
setup=q35('setup.py').replace("/kaggle/working/q35'","/kaggle/working/test8'"); assert 'working/test8' in setup
blob=base64.b64encode(gzip.compress(json.dumps([d.items(),d.earlier(),(here/'calibration.txt').read_text()],ensure_ascii=False).encode(),mtime=0)).decode()
data="import gzip,base64\nitems,earlier,novel=json.loads(gzip.decompress(base64.b64decode('''\n"+'\n'.join(textwrap.wrap(blob,120))+"\n''')))\nprint(len(items),'chats',sum(len(c['qs']) for c in items),'questions')"
run="""WEIGHTS,alike=layer_budgets(novel); print('Share of memory per attention layer',np.round(WEIGHTS,2))
rows,info=run8(items,earlier,embed,WEIGHTS,save8)
print('Same answers as Test 7:',same_as_test7(rows,earlier))"""
look="""import pandas as pd
table=table8(rows); compared=compare8(rows); decision=verdict8(compared); decision['same_as_test7']=same_as_test7(rows,earlier)
(root/'verdict.json').write_text(json.dumps(decision)); save8(rows,info,dict(summary=table,comparisons=compared))
display(pd.DataFrame(table)); display(pd.DataFrame(compared)); display(pd.DataFrame(info)); print(json.dumps(decision,indent=1))"""
link="""import os
from IPython.display import FileLink
os.chdir('/kaggle/working')
print('Finished. Download this file before closing:',os.path.getsize('test8.zip'),'bytes')
FileLink('test8.zip')"""
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
book=nb.v4.new_notebook(cells=[md((here/'README.md').read_text()),code(setup),code(q35('prompt.py')),code(r1[:r1.index('def encode(')]),
    code(shared),code(old),code((here/'study.py').read_text()),code((here/'embed.py').read_text()),code(data),code(run),code(look),code(link)])
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
for c in book.cells:
    if c.cell_type=='code': compile(c.source,'cell','exec')
nb.validate(book); nb.write(book,here/'kaggle/Test8.ipynb')
meta=json.loads((root/'q35/kaggle/kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-test8-ours-vs-epicache',title='KV Test8 ours vs epicache',code_file='Test8.ipynb')
assert meta['is_private']; (here/'kaggle/kernel-metadata.json').write_text(json.dumps(meta,indent=2))
