import base64,gzip,importlib.util,json,textwrap
from pathlib import Path
import nbformat as nb
here=Path(__file__).resolve().parent; root=here.parent
s=importlib.util.spec_from_file_location('d8b',here/'data.py'); d=importlib.util.module_from_spec(s); s.loader.exec_module(d)
src=lambda n:(root/n/'study.py').read_text(); own=lambda n:(here/n).read_text()
r1,t,t2,t4,t6,t7,t8=src('r1'),src('q35'),src('test2'),src('test4'),src('test6'),src('test7'),src('test8')
base=t[:t.index('def run(')].replace('assert ATT and LIN and','assert ATT and'); assert 'ATT and LIN' not in base
code_=[own('setup.py'),r1[:r1.index('def encode(')],'import gc,math\nfrom statistics import median',base,t4[t4.index('INTRO='):t4.index('def used(')],
    t6[t6.index('first_ids='):t6.index('def supported(')],t7[:t7.index('CONDITIONS=')],t7[t7.index('def chunk_dates('):t7.index('def run7(')],t8[:t8.index('def run8(')],own('study.py')]
library='\n'.join(code_); main=library+'\n'+own('main.py'); compile(main,'main','exec'); (here/'library.txt').write_text(library)
blob=base64.b64encode(gzip.compress(json.dumps([d.items(),(root/'test8/calibration.txt').read_text()],ensure_ascii=False).encode(),mtime=0)).decode()
data="import os,gzip,base64,json\nos.makedirs('/tmp/job',exist_ok=True); os.chdir('/tmp/job')\nopen('data.json','wb').write(gzip.decompress(base64.b64decode('''\n"+'\n'.join(textwrap.wrap(blob,120))+"\n''')))\nprint(sum(len(x['qs']) for x in json.load(open('data.json'))[0]),'questions')"
go='''import subprocess,sys,threading
subprocess.run([sys.executable,'embed.py'],check=True)
def follow(kind,gpu):
    p=subprocess.Popen([sys.executable,'-u','main.py',kind],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM='false'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    last=[]
    for line in p.stdout:
        last=(last+[line])[-25:]
        if line.startswith(kind): print(line,end='',flush=True)
    if p.wait(): print(kind,'FAILED\\n',''.join(last),flush=True)
jobs=[threading.Thread(target=follow,args=x) for x in (('qwen35',0),('qwen25',1))]
for j in jobs: j.start()
for j in jobs: j.join()'''
look='''exec(open('report.py').read())
rows=[r for k in ('qwen25','qwen35') if (root/f'{k}.json').exists() for r in json.loads((root/f'{k}.json').read_text())]
complete=all((root/f'{k}-info.json').exists() for k in ('qwen25','qwen35')); print('Both models finished:',complete)
table,compared=report(rows); pd.DataFrame(table).to_csv(root/'summary.csv',index=False); pd.DataFrame(compared).to_csv(root/'comparisons.csv',index=False)
display(pd.DataFrame(table)); display(pd.DataFrame(compared))
if complete:
    decision=verdict(table,compared); (root/'verdict.json').write_text(json.dumps(decision)); print(json.dumps(decision,indent=1))
shutil.make_archive(str(root),'zip',root)'''
link='''from IPython.display import FileLink
os.chdir('/kaggle/working')
print('Finished. Download this file before closing:',os.path.getsize('test8b.zip'),'bytes')
FileLink('test8b.zip')'''
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell; put=lambda name,text:code(f'%%writefile /tmp/job/{name}\n'+text)
book=nb.v4.new_notebook(cells=[md(own('README.md')),code(data),put('main.py',main),put('embed.py',own('embed.py')),put('report.py',own('report.py')),code(go),code(look),code(link)])
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
for c in book.cells:
    if c.cell_type=='code' and not c.source.startswith('%%'): compile(c.source,'cell','exec')
nb.validate(book); nb.write(book,here/'kaggle/Test8B.ipynb')
meta=json.loads((root/'q35/kaggle/kernel-metadata.json').read_text()); meta.update(id='neeharika1220/kv-test8b-fair-epicache-check',title='KV Test8B fair epicache check',code_file='Test8B.ipynb')
assert meta['is_private']; (here/'kaggle/kernel-metadata.json').write_text(json.dumps(meta,indent=2))
