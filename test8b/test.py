"""Runs the shipped main.py on the CPU with tiny random models."""
import json,os,re,subprocess,sys,tempfile
from pathlib import Path
import nbformat
part,kind=sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None; here=Path(__file__).resolve().parent; job=Path(tempfile.mkdtemp()); os.chdir(job)
cells=[c.source for c in nbformat.read(here/'kaggle/Test8B.ipynb',4).cells if c.cell_type=='code']; exec(cells[0].replace('/tmp/job',str(job)))
main=cells[1].split('\n',1)[1]
if part in ('run','keep'):
    TOK=dict(qwen35='/tmp/q35tok',qwen25='/tmp/q25tok')[kind]; cfg=json.loads(Path(TOK,'config.json').read_text())
    fake=f"""
from transformers import Qwen3_5TextConfig,Qwen2Config
torch.manual_seed(0); torch.set_num_threads(4); tok=AutoTokenizer.from_pretrained({TOK!r}); device='cpu'
if KIND=='qwen35':
    c=json.load(open({TOK!r}+'/config.json'))['text_config']; c.update(hidden_size=32,intermediate_size=64,num_hidden_layers=8,layer_types=c['layer_types'][:8],num_attention_heads=4,num_key_value_heads=2,head_dim=16,linear_key_head_dim=8,linear_value_head_dim=8,linear_num_key_heads=2,linear_num_value_heads=4,dtype='float32')
    model=Qwen3_5ForCausalLM(Qwen3_5TextConfig(**c))
else:
    from transformers import Qwen2ForCausalLM
    model=Qwen2ForCausalLM(Qwen2Config(vocab_size=151936,hidden_size=64,intermediate_size=64,num_hidden_layers=3,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=32768))
model.config._attn_implementation='sdpa'; model=model.eval().float(); text_config=model.config
"""
    a=main.index('tok=AutoTokenizer'); b=main.index('def finite()'); main=main[:a]+fake+main[b:]
    main=main.replace("torch.cuda.get_device_name(0)","'cpu'").replace("Path('/kaggle/working/test8b')",f"Path('{job}/out')")
    main=main.replace('items,novel=json.load',"CAP=5; BLOCK=700; FOUR=1500\nitems,novel=json.load"); Path('main.py').write_text(main)
    if part=='keep':       # with room for everything, every version must equal the full chat
        main=main[:main.index('CAP=5; BLOCK')]+'''
BLOCK=700; items,novel=json.load(open('data.json')); ids=layout(items[-1]['history'])[0][:2000]; n=len(ids); s=layout(items[-1]['history'])[2]; full=prefill(ids); BIGB=[10**6]*len(ATT)
p=encode(items[-1]['qs'][0]['prompt'])+encode(suffix); g=encode(GUIDE+suffix+'Jon said, "hello"')
def out(c,v=None):
    STATE['valid']=v; x=forward(torch.tensor([p]),view(c),n); STATE['valid']=None; return x
want=out(full); same=lambda x:float((x-want).abs().max())<1e-4*float(want.abs().max())+1e-5
sc=run(g,view(full),n,tape=True); c,v=epi_read(ids,g,BIGB); assert same(out(c,v)); assert same(out(our_read(ids,s,10**6))); assert same(out(*keep_best(full,None,sc,BIGB))) and same(out(*keep_even(full,sc,10**6)))
c,v=keep_best(full,None,sc,[200]*len(ATT)); assert not same(out(c,v)) and all(int(v[i].sum())==200*H for i in ATT); c,_=keep_even(full,sc,200); assert not same(out(c)) and all(c.layers[i].keys.size(2)==200 for i in ATT)
best=run(p,view(full),n,tape=True)[ATT[0]]; assert abs(float(best.max()))<=1 and best.shape==(H,n); print(KIND,'unlimited memory equals the full chat, limited memory does not OK')
'''
        Path('main.py').write_text(main); r=subprocess.run([sys.executable,'main.py',kind],capture_output=True,text=True); print(r.stdout.splitlines()[-1]); assert r.returncode==0,r.stderr[-2500:]; sys.exit()
    items,novel=json.load(open('data.json')); small=[]
    for it in items[-2:]: small.append(dict(it,history=it['history'][:14000],dates=[d for d in it['dates'] if d[1]<14000],turns=it['turns'][:64],qs=it['qs'][:3]))
    json.dump([small,novel[:9000]],open('data.json','w')); import numpy as np
    e=(here/'embed.py').read_text(); ns=dict(items=small,texts=[]); exec(e[e.index('texts=[]'):e.index('out=[]')],ns); v=np.random.default_rng(0).normal(size=(len(ns['texts']),64)); np.save('vectors.npy',(v/np.linalg.norm(v,axis=1,keepdims=True)).astype('float32')); json.dump(ns['texts'],open('texts.json','w'))
    p=subprocess.run([sys.executable,'main.py',kind],capture_output=True,text=True); print('\n'.join(l for l in p.stdout.splitlines() if l.startswith(kind))); assert p.returncode==0,p.stderr[-2500:]
    rows=json.load(open(f'out/{kind}.json')); size=lambda c:[r['tokens_kept'] for r in rows if r['condition']==c]; assert len(rows)==2*3*10
    assert abs(sum(size('ours'))/sum(size('epi_block'))-1)<.05 and max(size('epi_block_4k'))<=1500 and max(size('exact'))<=max(size('epi_full'))+1; print(kind,'end-to-end OK, tokens',{c:round(sum(size(c))/6) for c in ('full','ours','epi_block','epi_block_4k','epi_even_4k','exact')})
if part=='rule':
    ns={}; exec((here/'report.py').read_text().replace("Path('/kaggle/working/test8b')","Path('.')"),ns); import random
    def world(epi4,epi,ours35):
        g=random.Random(0); rows=[]
        for m in ('qwen25','qwen35'):
            for i in range(177):
                for c in ('full','ours','ours_block','epi_block','epi_block_4k','epi_full','epi_full_4k','epi_even_4k','exact','exact_4k'):
                    p=dict(full=.6,epi_block_4k=epi4,epi_block=epi).get(c,.55 if m=='qwen25' else ours35); rows.append(dict(model=m,id=str(i),condition=c,score=float(g.random()<p),category='single-hop',tokens_kept=1,answer='x'))
        return ns['verdict'](*ns['report'](rows,500))['decision']
    got=[world(.1,.1,.55),world(.4,.2,.55),world(.4,.2,.2),world(.55,.6,.5)]; assert got[0].startswith('NOT') and 'BOTH' in got[1] and 'ONLY ONE' in got[2] and 'NOT CLEARLY' in got[3],got; print('decision rule OK')
    items,_=json.load(open('data.json')); bad=0
    for it in items:
        assert all(it['history'][a:b].startswith('DATE: ') for a,b in it['dates']) and 'unknown' not in it['history'][:400].lower() and all('Question: '+q['question'] in q['prompt'] for q in it['qs'])
    print('chat format and prompts OK',[(it['id'],len(it['history'])) for it in items])
