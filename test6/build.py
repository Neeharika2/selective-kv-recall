import base64,gzip,importlib.util,json,textwrap
from pathlib import Path
import nbformat as nb
here=Path(__file__).resolve().parent; root=here.parent
s=importlib.util.spec_from_file_location('d6',here/'data.py'); d=importlib.util.module_from_spec(s); s.loader.exec_module(d)
q35=lambda p:(root/'q35'/p).read_text()
r1=(root/'r1/study.py').read_text(); t=q35('study.py'); src=lambda n:(root/n/'study.py').read_text(); t2,t4,t5=src('test2'),src('test4'),src('test5')
shared='import gc,math\nfrom statistics import median\n'+t[:t.index('def run(')]+t2[t2.index('def bm25('):t2.index('def date_tokens(')]
old=t4[:t4.index('def answer(')]+'\n'+t5[:t5.index('def search_features(')]
setup=q35('setup.py').replace("/kaggle/working/q35'","/kaggle/working/test6'"); assert 'working/test6' in setup
blob=base64.b64encode(gzip.compress(json.dumps(d.chats(),ensure_ascii=False).encode(),mtime=0)).decode()
data="import gzip,base64\nchats=json.loads(gzip.decompress(base64.b64decode('''\n"+'\n'.join(textwrap.wrap(blob,120))+"\n''')))\nprint(len(chats),'chats',sum(len(c['qs']) for c in chats),'questions')"
run="""rows=run6(chats,save6)
print(Counter(r['group'] for r in rows))"""
look="""import pandas as pd
pol=policies(rows); table=table6(rows,pol); compared=compare6(rows,pol); decision=verdict6(table,compared)
save6(rows,dict(summary=table,comparisons=compared))
(root/'verdict.json').write_text(json.dumps(decision)); shutil.make_archive(str(root),'zip',root)
display(pd.DataFrame(table)); display(pd.DataFrame(compared)); print(json.dumps(decision,indent=1))"""
link="""import os
from IPython.display import FileLink
os.chdir('/kaggle/working')
print('Finished. Download this file before closing:',os.path.getsize('test6.zip'),'bytes')
FileLink('test6.zip')"""
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
book=nb.v4.new_notebook(cells=[md((here/'README.md').read_text()),code(setup),code(q35('prompt.py')),code(r1[:r1.index('def encode(')]),
    code(shared),code(old),code((here/'study.py').read_text()),code(data),code(run),code(look),code(link)])
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
for c in book.cells:
    if c.cell_type=='code': compile(c.source,'cell','exec')
nb.validate(book); nb.write(book,here/'kaggle/Test6.ipynb')
meta=json.loads((root/'q35/kaggle/kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-test6-two-step-trigger',title='KV Test6 two step trigger',code_file='Test6.ipynb')
assert meta['is_private']; (here/'kaggle/kernel-metadata.json').write_text(json.dumps(meta,indent=2))
