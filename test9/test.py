"""Runs the shipped main.py on the CPU with a tiny random model."""
import json,os,subprocess,sys,tempfile
from pathlib import Path
import nbformat
part=sys.argv[1]; here=Path(__file__).resolve().parent; job=Path(tempfile.mkdtemp())
cells=[c.source for c in nbformat.read(here/'kaggle/Test9.ipynb',4).cells if c.cell_type=='code']; exec(cells[0].replace('/tmp/job',str(job)+'/w')); main=cells[1].split('\n',1)[1]; Path('report.py').write_text(cells[2].split('\n',1)[1])
if part in ('same','run'):
    fake="""
from transformers import Qwen3_5TextConfig
torch.manual_seed(0); torch.set_num_threads(4); tok=AutoTokenizer.from_pretrained('/tmp/q35tok'); device='cpu'
c=json.load(open('/tmp/q35tok/config.json'))['text_config']; c.update(hidden_size=32,intermediate_size=64,num_hidden_layers=8,layer_types=c['layer_types'][:8],num_attention_heads=4,num_key_value_heads=2,head_dim=16,linear_key_head_dim=8,linear_value_head_dim=8,linear_num_key_heads=2,linear_num_value_heads=4,dtype='float32')
model=Qwen3_5ForCausalLM(Qwen3_5TextConfig(**c)); model.config._attn_implementation='sdpa'; model=model.eval().float(); text_config=model.config
"""
    a=main.index('tok=AutoTokenizer'); b=main.index('def finite()'); main=main[:a]+fake+main[b:]; main=main.replace("torch.cuda.get_device_name(0)","'cpu'").replace("Path('/kaggle/working/test9')",f"Path('{job}/out')")
    data,earlier=json.load(open('data.json'))
    for c in data['chats']: c.update(body=c['body'][:9000],dates=[d for d in c['dates'] if d[1]<9000],qs=c['qs'][:2])
    if part=='run':
        for c in data['chats']: c.update(body=c['body'][:6500],dates=[d for d in c['dates'] if d[1]<6500])
    data['chats']=data['chats'][:3 if part=='same' else 2]; json.dump([data,earlier],open('data.json','w'))
if part=='same':
    main=main[:main.index('data,earlier=json.load')]+'''
CAP=6; BLOCK=700; READ=600; data,earlier=json.load(open('data.json')); h,dates=joined(data,1,2); assert all(h[a:b].startswith('DATE: ') for a,b in dates) and h.startswith(data['head']+data['chats'][1]['body'])
ids,off,s,m=layout(h); n=len(ids); p=encode(data['chats'][1]['qs'][0]['prompt'])+encode(suffix)
def out(c): return forward(torch.tensor([p]),view(c),n)
close=lambda a,b:float((a-b).abs().max())<1e-4*float(b.abs().max())+1e-5
full=prefill(ids); want=out(full); a=[answer_in_place(full,p,n,tick())['answer'] for _ in range(2)]; assert a[0]==a[1]==answer(view(full),p,n,CAP,tick())['answer'] and close(out(full),want)
# KV sent away in blocks with a limited GPU cache, then brought back = the same tokens picked from a cache that never left
store,kept=read_offloaded(ids,s,m); assert kept.layers[ATT[0]].keys.size(2)==s+n-s-m*C
whole,pos,every=DynamicCache(config=text_config),0,{i:[[],[]] for i in ATT}
for at in range(0,n,BLOCK):
    q=ids[at:at+BLOCK]; forward(torch.tensor([q]),whole,pos); pos+=len(q)
    for i in ATT:
        for b,name in enumerate(('keys','values')):
            x=getattr(whole.layers[i],name); every[i][b].append(x[:,:,-len(q):].clone())
            if x.size(2)>READ: setattr(whole.layers[i],name,torch.cat([x[:,:,:s],x[:,:,-(READ-s):]],2))
for i in ATT: whole.layers[i].keys,whole.layers[i].values=(torch.cat(x,2) for x in every[i])
old=sorted(random.Random(0).sample(range(s,s+m*C),300)); keep=torch.tensor(list(range(s))+old+list(range(s+m*C,n)))
back=recall(store,kept,old,s); pick=view(whole,keep); assert all(torch.allclose(getattr(back.layers[i],k),getattr(pick.layers[i],k),atol=1e-4) for i in ATT for k in ('keys','values')) and close(out(back),out(pick))
before=out(recall(store,kept,old,s)); answer(recall(store,kept,old,s),p,n,CAP,tick()); assert torch.equal(before,out(recall(store,kept,old,s)))      # questions do not change the stored state
READ=STAGE=10**6//100; store,kept=read_offloaded(ids,s,m); assert close(out(recall(store,kept,list(range(s,s+m*C)),s)),want)                                     # everything brought back = whole chat
print('gpu checks: offload, recall and in-place answering are exact OK')
'''
    Path('main.py').write_text(main); r=subprocess.run([sys.executable,'main.py','qwen35','gpu0'],capture_output=True,text=True); print(r.stdout[-300:]); assert r.returncode==0,r.stderr[-2500:]
if part=='run':
    main=main.replace('data,earlier=json.load',"CAP=3; BLOCK=700; READ=600; FEW=1; peak=lambda:1.0\ndata,earlier=json.load"); Path('main.py').write_text(main)
    ps=[subprocess.Popen([sys.executable,'main.py','qwen35',k],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) for k in ('gpu0','gpu1')]; logs=[p.communicate()[0] for p in ps]; assert not any(p.returncode for p in ps),logs[0][-2000:]+logs[1][-2000:]
    look=cells[4].replace('display(','print(').replace("len(cells)==15","len(cells)==6"); rep=(Path('report.py')).read_text().replace("Path('/kaggle/working/test9')",f"Path('{job}/out')"); Path('report.py').write_text(rep); exec(look)
    assert complete and len({(r['id'],r['condition'],r['chats_joined']) for r in rows})==len(rows)==2*3*(2*5+1); print('end-to-end OK')
if part=='rule':
    ns={}; exec(Path('report.py').read_text(),ns)
    def world(ours,mem,ms):
        rows=[dict(chats_joined=4,id=str(i),condition=c,score=float(i%100<100*(ours if c=='ours' else .5)),first_token_ms=ms if c=='ours' else 500,total_ms=1,peak_mib=mem if c=='ours' else 3000,read_tokens=1) for i in range(200) for c in ns['ORDER']]
        return ns['verdict'](*ns['report'](rows,[dict(chat='x',chats_joined=4,ours_read_peak_mib=300,full_read_peak_mib=3000)],300))['decision']
    got=[world(.5,300,100),world(.4,300,100),world(.5,2900,100),world(.5,300,450)]; assert got[0].startswith('ALL') and got[1].endswith('accuracy') and got[2].endswith('memory') and got[3].endswith('speed'),got; print('decision rule OK')
