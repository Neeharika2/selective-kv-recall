import base64,gzip,json,textwrap
from pathlib import Path
import nbformat as nb
from data import locomo,synthetic
here=Path(__file__).resolve().parent; root=here.parent
read=lambda p:(here/p).read_text()
r1=(root/'r1/study.py').read_text(); scoring=r1[:r1.index('def encode(')]
blob=base64.b64encode(gzip.compress(json.dumps(synthetic()+locomo(),ensure_ascii=False).encode(),mtime=0)).decode()
data="import gzip,base64\nitems=json.loads(gzip.decompress(base64.b64decode('''\n"+'\n'.join(textwrap.wrap(blob,120))+"\n''')))\nprint(len(items),'histories',sum(len(i['qs']) for i in items),'questions')"
go="""import pandas as pd
rows=run(items,save)
assert len(rows)==150*len(CONDITIONS)
display(pd.DataFrame(summarize(rows)))
display(pd.DataFrame(compare(rows)))
print(json.dumps(verdict(rows),indent=1))"""
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell
book=nb.v4.new_notebook(cells=[md(read('README.md')),code(read('setup.py')),code(read('prompt.py')),code(scoring),code(read('study.py')),code(data),code(go)])
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
for c in book.cells:
    if c.cell_type=='code': compile(c.source,'cell','exec')
nb.validate(book); nb.write(book,here/'kaggle/Q1.ipynb')
meta=dict(id='neeharika1220/kv-q1-qwen35-old-kv',title='KV Q1 Qwen35 Old KV',code_file='Q1.ipynb',language='python',
    kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=True,keywords=[],
    dataset_sources=[],kernel_sources=[],competition_sources=[],model_sources=[],machine_shape='NvidiaTeslaT4')
(here/'kaggle/kernel-metadata.json').write_text(json.dumps(meta,indent=2))
