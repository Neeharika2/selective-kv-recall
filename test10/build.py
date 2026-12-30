import base64,gzip,importlib.util,json,textwrap
from pathlib import Path
import nbformat as nb
here=Path(__file__).resolve().parent; root=here.parent
s=importlib.util.spec_from_file_location('d10',here/'data.py'); d=importlib.util.module_from_spec(s); s.loader.exec_module(d)
src=lambda n:(root/n/'study.py').read_text(); own=lambda n:(here/n).read_text()
r1,t,t4,t7,t8,t9=src('r1'),src('q35'),src('test4'),src('test7'),src('test8'),src('test9')
setup=(root/'test8b/setup.py').read_text().replace('/working/test8b','/working/test10'); assert 'working/test10' in setup
base=t[:t.index('def run(')].replace('assert ATT and LIN and','assert ATT and')
code_=[setup,r1[:r1.index('def encode(')],'import gc,math\nfrom statistics import median',base,t4[t4.index('INTRO='):t4.index('class Offloaded')],t4[t4.index('def answer('):t4.index('def one(')],
    t7[:t7.index('CONDITIONS=')],t7[t7.index('def chunk_dates('):t7.index('def run7(')],t8[:t8.index('def importance(')],t9[:t9.index('def run9(')],own('codec.py'),own('study.py')]
library='\n'.join(code_); main=library+'\nKIND=sys.argv[2]\n'+own('main.py'); compile(main,'main','exec')
blob=base64.b64encode(gzip.compress(json.dumps([d.items(),d.earlier(),d.books()],ensure_ascii=False).encode(),mtime=0)).decode()
old=nb.read(root/'test9/kaggle/Test9.ipynb',4); cells=[c.source for c in old.cells if c.cell_type=='code']
data=cells[0][:cells[0].index("'''\n")+4]+'\n'.join(textwrap.wrap(blob,120))+cells[0][cells[0].rindex("\n'''"):]
go=cells[3]
look='''exec(open('report.py').read())
parts=[json.loads(p.read_text()) for p in (root/'gpu0.json',root/'gpu1.json') if p.exists()]; rows=[r for p in parts for r in p['rows']]; cells=[c for p in parts for c in p['cells']]
info=[json.loads(p.read_text()) for p in (root/'gpu0-info.json',root/'gpu1-info.json') if p.exists()]; complete=len(info)==2 and len(cells)==10; print('Everything finished:',complete,'| same answers as Test 9:',[i['same_as_test9'] for i in info])
table,compared=report(rows,cells)
for name,x in (('summary',table),('comparisons',compared),('chats',cells)): pd.DataFrame(x).to_csv(root/f'{name}.csv',index=False); display(pd.DataFrame(x))
if complete: decision=verdict(compared); (root/'verdict.json').write_text(json.dumps(decision)); print(json.dumps(decision,indent=1))
shutil.make_archive(str(root),'zip',root)'''
link=cells[5].replace('test9.zip','test10.zip'); assert link.count('test10.zip')==2
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell; put=lambda name,text:code(f'%%writefile /tmp/job/{name}\n'+text)
book=nb.v4.new_notebook(cells=[md(own('README.md')),code(data),put('main.py',main),put('report.py',own('report.py')),code(go),code(look),code(link)])
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
for c in book.cells:
    if c.cell_type=='code' and not c.source.startswith('%%'): compile(c.source,'cell','exec')
nb.validate(book); nb.write(book,here/'kaggle/Test10.ipynb')
meta=json.loads((root/'q35/kaggle/kernel-metadata.json').read_text()); meta.update(id='neeharika1220/kv-test10-compress-and-close-gaps',title='KV Test10 compress and close gaps',code_file='Test10.ipynb')
assert meta['is_private']; (here/'kaggle/kernel-metadata.json').write_text(json.dumps(meta,indent=2))
