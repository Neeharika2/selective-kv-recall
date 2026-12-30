import base64,gzip,importlib.util,json,textwrap
from pathlib import Path
import nbformat as nb
here=Path(__file__).resolve().parent; root=here.parent
s=importlib.util.spec_from_file_location('d5',here/'data.py'); d=importlib.util.module_from_spec(s); s.loader.exec_module(d)
q35=lambda p:(root/'q35'/p).read_text()
r1=(root/'r1/study.py').read_text(); t=q35('study.py'); shared='import gc\n'+t[:t.index('def run(')]
setup=q35('setup.py').replace("/kaggle/working/q35'","/kaggle/working/test5'"); assert 'working/test5' in setup
blob=base64.b64encode(gzip.compress(json.dumps(d.chats(),ensure_ascii=False).encode(),mtime=0)).decode()
data="import gzip,base64\nchats=json.loads(gzip.decompress(base64.b64decode('''\n"+'\n'.join(textwrap.wrap(blob,120))+"\n''')))\nprint(len(chats),'chats',sum(len(c['qs']) for c in chats),'questions')"
run="""rows,sig=run5(chats); save_signals(rows,sig)
print(Counter(r['group'] for r in rows))"""
look="""import pandas as pd
scores=signals(rows,sig); table=table5(rows,scores); compared=compare5(rows,scores); decision=verdict5(table,compared)
save5(rows,scores,table,compared,decision)
display(pd.DataFrame(table)); display(pd.DataFrame(compared)); print(json.dumps(decision,indent=1))"""
link="""import os
from IPython.display import FileLink
os.chdir('/kaggle/working')
print('Finished. Download this file before closing:',os.path.getsize('test5.zip'),'bytes')
FileLink('test5.zip')"""
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
book=nb.v4.new_notebook(cells=[md((here/'README.md').read_text()),code(setup),code(q35('prompt.py')),code(r1[:r1.index('def encode(')]),
    code(shared),code((here/'study.py').read_text()),code(data),code(run),code(look),code(link)])
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
for c in book.cells:
    if c.cell_type=='code': compile(c.source,'cell','exec')
nb.validate(book); nb.write(book,here/'kaggle/Test5.ipynb')
meta=json.loads((root/'q35/kaggle/kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-test5-trigger-signal',title='KV Test5 trigger signal',code_file='Test5.ipynb')
assert meta['is_private']; (here/'kaggle/kernel-metadata.json').write_text(json.dumps(meta,indent=2))
