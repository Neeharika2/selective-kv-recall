import base64,gzip,importlib.util,json,textwrap
from pathlib import Path
import nbformat as nb
here=Path(__file__).resolve().parent; root=here.parent
s=importlib.util.spec_from_file_location('d9',here/'data.py'); d=importlib.util.module_from_spec(s); s.loader.exec_module(d)
src=lambda n:(root/n/'study.py').read_text(); own=lambda n:(here/n).read_text()
r1,t,t4,t7,t8=src('r1'),src('q35'),src('test4'),src('test7'),src('test8')
setup=(root/'test8b/setup.py').read_text().replace('/working/test8b','/working/test9'); assert 'working/test9' in setup
base=t[:t.index('def run(')].replace('assert ATT and LIN and','assert ATT and')
code_=[setup,r1[:r1.index('def encode(')],'import gc,math\nfrom statistics import median',base,t4[t4.index('INTRO='):t4.index('class Offloaded')],t4[t4.index('def answer('):t4.index('def one(')],
    t7[:t7.index('CONDITIONS=')],t7[t7.index('def chunk_dates('):t7.index('def run7(')],t8[:t8.index('def importance(')],own('study.py')]
library='\n'.join(code_); main=library+'\n'+own('main.py'); compile(main,'main','exec')
blob=base64.b64encode(gzip.compress(json.dumps([d.items(),d.earlier()],ensure_ascii=False).encode(),mtime=0)).decode()
data="import os,gzip,base64,json,shutil\nshutil.rmtree('/tmp/job',ignore_errors=True); os.makedirs('/tmp/job'); os.chdir('/tmp/job')\nopen('data.json','wb').write(gzip.decompress(base64.b64decode('''\n"+'\n'.join(textwrap.wrap(blob,120))+"\n''')))\nprint(sum(len(x['qs']) for x in json.load(open('data.json'))[0]['chats']),'questions')"
go='''import subprocess,sys,threading,torch
if torch.cuda.device_count()<2: raise RuntimeError('Select GPU T4 x2 and start a new session.')
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-4B',revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a')
def follow(name,gpu):
    p=subprocess.Popen([sys.executable,'-u','main.py','qwen35',name],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM='false',PYTORCH_ALLOC_CONF='expandable_segments:True'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    last=[]
    for line in p.stdout:
        last=(last+[line])[-25:]
        if line.startswith('gpu'): print(line,end='',flush=True)
    if p.wait(): print(name,'FAILED\\n',''.join(last),flush=True)
jobs=[threading.Thread(target=follow,args=x) for x in (('gpu0',0),('gpu1',1))]
for j in jobs: j.start()
for j in jobs: j.join()'''
look='''exec(open('report.py').read())
parts=[json.loads(p.read_text()) for p in (root/'gpu0.json',root/'gpu1.json') if p.exists()]; rows=[r for p in parts for r in p['rows']]; cells=[c for p in parts for c in p['cells']]
info=[json.loads(p.read_text()) for p in (root/'gpu0-info.json',root/'gpu1-info.json') if p.exists()]; complete=len(info)==2 and len(cells)==15; print('Everything finished:',complete,'| model size on GPU (MiB):',[i['weights_mib'] for i in info],'| whole-chat answers same as Test 8B:',[i['same_as_test8b'] for i in info])
table,compared,reading=report(rows,cells)
for name,x in (('summary',table),('comparisons',compared),('reading',reading)): pd.DataFrame(x).to_csv(root/f'{name}.csv',index=False); display(pd.DataFrame(x))
if complete: decision=verdict(table,compared,reading); (root/'verdict.json').write_text(json.dumps(decision)); print(json.dumps(decision,indent=1))
shutil.make_archive(str(root),'zip',root)'''
link='''from IPython.display import FileLink
os.chdir('/kaggle/working')
print('Finished. Download this file before closing:',os.path.getsize('test9.zip'),'bytes')
FileLink('test9.zip')'''
# KIND chooses the model inside setup; afterwards it is only the name of this program
main=main.replace("\n"+own('main.py')[:20],"\nKIND=sys.argv[2]\n"+own('main.py')[:20],1); assert main.count('KIND=sys.argv[2]')==1
md,code=nb.v4.new_markdown_cell,nb.v4.new_code_cell; put=lambda name,text:code(f'%%writefile /tmp/job/{name}\n'+text)
book=nb.v4.new_notebook(cells=[md(own('README.md')),code(data),put('main.py',main),put('report.py',own('report.py')),code(go),code(look),code(link)])
book.metadata.kernelspec=dict(name='python3',language='python',display_name='Python 3')
for c in book.cells:
    if c.cell_type=='code' and not c.source.startswith('%%'): compile(c.source,'cell','exec')
nb.validate(book); nb.write(book,here/'kaggle/Test9.ipynb')
meta=json.loads((root/'q35/kaggle/kernel-metadata.json').read_text()); meta.update(id='neeharika1220/kv-test9-real-memory-and-speed',title='KV Test9 real memory and speed',code_file='Test9.ipynb')
assert meta['is_private']; (here/'kaggle/kernel-metadata.json').write_text(json.dumps(meta,indent=2))
