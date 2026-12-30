"""Runs the shipped main.py on the CPU with a tiny random model (same, run) or checks the decision rule."""
import json,os,subprocess,sys,tempfile
from pathlib import Path
import nbformat
part=sys.argv[1]; here=Path(__file__).resolve().parent; job=Path(tempfile.mkdtemp())
cells=[c.source for c in nbformat.read(here/'kaggle/Test10.ipynb',4).cells if c.cell_type=='code']; exec(cells[0].replace('/tmp/job',str(job)+'/w')); main=cells[1].split('\n',1)[1]; Path('report.py').write_text(cells[2].split('\n',1)[1])
if part in ('same','run'):
    fake="""
from transformers import Qwen3_5TextConfig
torch.manual_seed(0); torch.set_num_threads(4); tok=AutoTokenizer.from_pretrained('/tmp/q35tok'); device='cpu'
c=json.load(open('/tmp/q35tok/config.json'))['text_config']; c.update(hidden_size=32,intermediate_size=64,num_hidden_layers=8,layer_types=c['layer_types'][:8],num_attention_heads=4,num_key_value_heads=2,head_dim=128,linear_key_head_dim=8,linear_value_head_dim=8,linear_num_key_heads=2,linear_num_value_heads=4,dtype='float32')
c['rope_parameters']=dict(c['rope_parameters'],mrope_section=[6,5,5])
model=Qwen3_5ForCausalLM(Qwen3_5TextConfig(**c)); model.config._attn_implementation='sdpa'; model=model.eval().float(); text_config=model.config
"""
    a=main.index('tok=AutoTokenizer'); b=main.index('def finite()'); main=main[:a]+fake+main[b:]; main=main.replace("torch.cuda.get_device_name(0)","'cpu'").replace("Path('/kaggle/working/test10')",f"Path('{job}/out')")
    data,earlier,books=json.load(open('data.json')); size=9000 if part=='same' else 6500
    for c in data['chats']: c.update(body=c['body'][:size],dates=[d for d in c['dates'] if d[1]<size],qs=c['qs'][:1])
    data['chats']=data['chats'][:2]; json.dump([data,earlier,books[:14000]],open('data.json','w'))
if part=='same':
    main=main[:main.index('data,earlier,books=json.load')]+'''
CAP=6; BLOCK=700; READ=600; STAGE=9000; data,earlier,books=json.load(open('data.json')); h,dates=joined(data,1,1); ids,off,s,m=layout(h); n=len(ids); p=encode(data['chats'][1]['qs'][0]['prompt'])+encode(suffix)
def out(c,pos=n): return forward(torch.tensor([p]),view(c),pos)
gap=lambda a,b:float((a-b).abs().max()/b.abs().max()); full=prefill(ids); want=out(full)
# positions: turning keys really is the same as having read the text at another place
k=torch.randn(1,H,50,D); assert gap(turn(turn(k,range(50)),[-x for x in range(50)]),k)<1e-5
at=lambda base:[x for x in (lambda c:(model(input_ids=torch.tensor([ids[:50]]),past_key_values=c,position_ids=torch.arange(base,base+50)[None],use_cache=True),c)[1].layers[ATT[0]].keys)(DynamicCache(config=text_config))][0][None]
assert gap(turn(at(0),[700]*50),at(700))<1e-3
# lighter attention gives the same answer
a=plain_attention; src=torch.randn; q,kk,v=src(1,Q,5,D),src(1,H,9000,D),src(1,H,9000,D)
class M: num_key_value_groups=Q//H; training=False; layer_idx=ATT[0]; scaling=D**-.5; is_causal=True
mask=torch.rand(1,1,5,9000)>.3; assert gap(light_attention(M,q,kk,v,mask,scaling=M.scaling)[0],light_before(M,q,kk,v,mask,scaling=M.scaling)[0])<1e-5
# recall from any store
store,kept=read_offloaded(ids,s,m); old=sorted(random.Random(0).sample(range(s,s+m*C),300)); base=out(recall(store,kept,old,s))
c,pos=bring_back(store,kept,old,s,n,False); assert pos==n and torch.equal(out(c,pos),base)
c,pos=bring_back(store,kept,old,s,n,True); assert pos==n-(m*C-300) and gap(out(c,pos),base)>1e-5
c,pos=bring_back(store,kept,list(range(s,s+m*C)),s,n,True); whole=out(recall(store,kept,list(range(s,s+m*C)),s)); assert pos==n and gap(out(c,pos),whole)<1e-4        # nothing to close, so nothing may change
samples=book_samples(books,1024); errors={}
for name,codec in dict(four=Four(),fine=Transform(samples,3.2),t60=Transform(samples,40),t10=Transform(samples,10)).items():
    ps=Packed(codec,store.host); real=bare(store.fetch(old),old); errors[name]=round(float((ps.fetch(old)-real).pow(2).mean()/real.var()),5); assert ps.host.shape==(n,codec.row)
    b,_=bring_back(ps,kept,old,s,n,False); g=gap(out(b),base); errors[name+'_out']=round(g,4); c1,p1=bring_back(ps,kept,old,s,n,True); c2,_=bring_back(store,kept,old,s,n,True); errors[name+'_closed']=round(gap(out(c1,p1),out(c2,p1)),4)
full_row=len(ATT)*2*H*D*2; print('gpu checks',errors,'bytes',full_row,{k:x.row for k,x in dict(f=Four(),t10=codec).items()}); assert errors['four']<.01 and errors['fine']<=errors['t10']<errors['t60'] and errors['fine_out']<.01 and codec.row<=full_row/10 and codec.row>full_row/10*.9
print('gpu positions, light attention and compressed recall OK')
'''
    Path('main.py').write_text(main); r=subprocess.run([sys.executable,'main.py','qwen35','gpu0'],capture_output=True,text=True); print(r.stdout[-700:]); assert r.returncode==0,r.stderr[-2500:]
if part=='run':
    main=main.replace('data,earlier,books=json.load',"CAP=2; BLOCK=700; READ=600; COPY=200; peak=lambda:1.0\ndata,earlier,books=json.load").replace('samples=book_samples(books)','samples=book_samples(books,1024)'); Path('main.py').write_text(main)
    ps=[subprocess.Popen([sys.executable,'main.py','qwen35',k],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) for k in ('gpu0','gpu1')]; logs=[p.communicate()[0] for p in ps]; assert not any(p.returncode for p in ps),logs[0][-2500:]+logs[1][-2500:]
    print([l for l in logs[0].splitlines() if l.startswith('gpu')]); rep=Path('report.py').read_text().replace("Path('/kaggle/working/test10')",f"Path('{job}/out')"); Path('report.py').write_text(rep); exec(cells[4].replace('display(','print(').replace("len(cells)==10","len(cells)==4"))
    assert complete and len({(r['id'],r['condition'],r['chats_joined']) for r in rows})==len(rows)==2*2*11; print('end-to-end OK')
if part=='rule':
    ns={}; exec(Path('report.py').read_text(),ns)
    def world(closed,t4,t10,t20):
        p=dict(ours_raw=.5,closed_raw=closed,ours_4bit=t4,ours_tc10=t10,ours_tc20=t20,closed_4bit=t4+closed-.5,closed_tc10=t10+closed-.5,closed_tc20=t20+closed-.5)
        rows=[dict(chats_joined=t,id=str(i),condition=c,answer='a',score=float((i*37)%200<200*p.get(c,.5)),first_token_ms=1,total_ms=1,peak_mib=1) for t in (1,4) for i in range(200) for c in ns['ORDER']]
        return ns['verdict'](ns['report'](rows,[dict(chats_joined=t,**{f'cpu_mib_{k}':1 for k in ns['STORES']}) for t in (1,4)],400)[1])
    a,b,c,e=world(.6,.5,.5,.5),world(.5,.5,.49,.3),world(.4,.5,.3,.3),world(.5,.3,.3,.3)
    assert 'HELPS' in a['gaps'] and a['decision'].startswith('20X') and b['decision'].startswith('10X') and 'HURTS' in c['gaps'] and c['decision'].startswith('ONLY') and e['decision'].startswith('NO '),(a,b,c,e); print('decision rule OK')
