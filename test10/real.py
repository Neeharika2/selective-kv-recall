"""Checks positions and compression on a real small model (Qwen3.5-0.8B, CPU) before using Kaggle. Not a result."""
import json,os,sys,tempfile
from pathlib import Path
import nbformat
here=Path(__file__).resolve().parent; job=Path(tempfile.mkdtemp())
cells=[c.source for c in nbformat.read(here/'kaggle/Test10.ipynb',4).cells if c.cell_type=='code']; exec(cells[0].replace('/tmp/job',str(job)+'/w')); main=cells[1].split('\n',1)[1]; sys.argv=['x','qwen35','gpu0']
a=main.index('tok=AutoTokenizer'); b=main.index('def finite()'); main=main[:a]+"torch.set_num_threads(8); tok=AutoTokenizer.from_pretrained('/tmp/q08'); device='cpu'; model=Qwen3_5ForCausalLM.from_pretrained('/tmp/q08',dtype=torch.float32,attn_implementation='sdpa').eval(); text_config=model.config\n"+main[b:]
main=main.replace("torch.cuda.get_device_name(0)","'cpu'").replace("Path('/kaggle/working/test10')",f"Path('{job}/out')"); exec(main[:main.index('\nKIND=sys.argv[2]')])
t0=time.time(); data,earlier,books=json.load(open('data.json')); c=data['chats'][0]; h=(data['head']+c['body'])[:14000]; ids,off,s,m=layout(h); n=len(ids); store,kept=read_offloaded(ids,s,m)
third=len(books)//3; samples=torch.cat([book_samples(books[i*third:i*third+13000],1024) for i in range(3)]); print('chat',n,'book tokens',len(samples),round(time.time()-t0),'s',flush=True)
def predict(cache,pos,p): x=torch.tensor([p]); return model(input_ids=x,past_key_values=cache,position_ids=torch.arange(pos,pos+len(p))[None],use_cache=True).logits[0].log_softmax(-1)
picks=[]
for q in range(4):
    r=random.Random(q); ch=sorted(r.sample(range(m),16)); a,b=(s+ch[r.randrange(16)]*C for _ in 'ab'); picks.append(([t for j in ch for t in range(s+j*C,s+(j+1)*C)],encode('\nRepeat the conversation:\n')+ids[a:a+C]))      # recalled text is asked for again, so the KV really matters
truth=[predict(bring_back(store,kept,w,s,n,False)[0],n,p) for w,p in picks]
def show(name,st,close):
    kl=[];top=[];nll=[]
    for (w,p),y in zip(picks,truth):
        cache,pos=bring_back(st,kept,w,s,n,close); z=predict(cache,pos,p); kl.append(float((y.exp()*(y-z)).sum(-1).mean())); top.append(float((y.argmax(-1)==z.argmax(-1)).float().mean())); t=torch.tensor(p[1:]); nll.append(float(-z[:-1].gather(1,t[:,None])[-C+8:].mean()))
    print(f'{name:16} change {mean(kl):.4f}  same next word {100*mean(top):.0f}%  loss when repeating {mean(nll):.3f}',flush=True)
show('raw',store,False); show('raw closed',store,True)
old=list(range(s,s+m*C)); real=bare(store.fetch(old[:3000]),old[:3000])
for name,make in (('4bit',Four),('tc10',lambda:Transform(samples,10)),('tc20',lambda:Transform(samples,20))):
    codec=make(); ps=Packed(codec,store.host); got=ps.fetch(old[:3000]); e=[round(float(((got[:,:,b]-real[:,:,b])**2).sum()/((real[:,:,b]-real[:,:,b].mean(0))**2).sum()),3) for b in (0,1)]
    show(f'{name} {len(ATT)*2*H*D*2/codec.row:.1f}x',ps,False); show(f'{name} closed',ps,True); print('   error in keys, values',e,'bits per part',getattr(codec,'bits','')); 
print(round(time.time()-t0),'s')
