"""E4 • fixed-history chunk selection study for Qwen2.5-0.5B-Instruct."""
import json, math, random, time, os, hashlib, re, csv
from collections import Counter
from pathlib import Path
from collections import defaultdict
from statistics import mean
import torch, transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

torch.set_grad_enabled(False)
torch.set_num_threads(4)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
root = Path(os.environ.get('E4_OUT','.'))
root.mkdir(parents=True,exist_ok=True)
model_dir = os.environ.get('E4_MODEL') or str(next(Path('/kaggle/input').rglob('config.json')).parent)
tok = AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,attn_implementation='sdpa',
    torch_dtype=torch.float16 if device=='cuda' else torch.float32).eval().to(device)
assert model.config.model_type=='qwen2'
print('Device',device,torch.__version__,transformers.__version__,flush=True)
C,S,W,K=64,4,256,4
def encode(s):
    return tok.encode(s,add_special_tokens=False)
def prefill(history):
    ids=torch.tensor([encode(history)],device=device)
    cache=DynamicCache()
    for part in ids.split(512,1):
        model.model(part,past_key_values=cache,use_cache=True)
    return [(l.keys,l.values) for l in cache.layers]

def denominator(q,vis):
    h,g,m,d=q.shape
    scores=(q.flatten(1,2)@vis.float().transpose(1,2)).view(h,g,m,-1)
    scores[...,-m:].masked_fill_(torch.ones(m,m,device=q.device,dtype=torch.bool).triu(1),-torch.inf)
    return scores.logsumexp(-1,keepdim=True)

def chunk_mass(q,x):
    h,g,m,d=q.shape
    count,width=x.shape[1:3]
    logits=(q.flatten(1,2)@x.float().flatten(1,2).transpose(1,2)).view(h,g,m,count,width)
    return logits.logsumexp(-1)+math.log(C/width)

def share(logmass,den):
    return (logmass-torch.logaddexp(den,logmass.logsumexp(-1,keepdim=True))).exp()

def forward(ids,past,n):
    pos=torch.arange(n,n+ids.size(1),device=device)[None,:]
    return model(ids,past_key_values=past,position_ids=pos,use_cache=True,logits_to_keep=1)

def rank(prefix,banks,off,n,item,full=False,scale=None):
    end=S+off*C
    past=DynamicCache()
    for i,(k,v) in enumerate(prefix):
        def keep(t):
            return t if full else torch.cat((t[:,:,:S],t[:,:,end:]),2)
        past.update(keep(k),keep(v),i)
    ids=torch.tensor([item['ids']],device=device)
    pos=torch.arange(n,n+ids.size(1),device=device)[None]
    cos,sin=model.model.rotary_emb(prefix[0][0],pos)
    raw=[]
    hooks=[l.self_attn.q_proj.register_forward_hook(lambda mod,args,out:raw.append(out))
           for l in model.model.layers]
    try:
        forward(ids,past,n)
    finally:
        for hook in hooks: hook.remove()
    totals=defaultdict(list)
    fit=[]
    for layer_id,(x,layer,bank) in enumerate(zip(raw,past.layers,banks,strict=True)):
        k=layer.keys
        _,h,_,d=k.shape
        x=x.view(1,ids.size(1),-1,d).transpose(1,2)
        a,b=x.chunk(2,-1)
        q=(x*cos[:,None]+torch.cat((-b,a),-1)*sin[:,None]).reshape(h,-1,ids.size(1),d)
        # Full queries already saw old keys. Remove those keys from denominator
        # here because the scoring function adds their exact mass once.
        vis=torch.cat((k[:,:,:S],k[:,:,end:]),2) if full else k
        q=q.float()/math.sqrt(d)
        exact=chunk_mass(q,bank['exact'])
        if not full:
            mean=chunk_mass(q,bank['mean'])
            labels=chunk_mass(q,bank['labels'])
            if scale is None:
                fit.append(torch.stack([x.logsumexp((1,2,3)) for x in (exact,mean,labels)]))
                continue
        den=denominator(q,vis[0])
        totals['oracle' if full else 'M6'].append(share(exact,den).mean((0,1,2)))
        if full: continue
        for j,(name,x) in enumerate([('M1',mean),('M2',labels)]):
            for variant,adjusted in [('raw',x),('cal',x+scale[j,layer_id,:,None,None,None])]:
                p=share(adjusted,den)
                totals[name+'_'+variant].append(p.mean((0,1,2)))
                if name=='M2':
                    totals['M5_'+variant].append(p[:,:,item['focus']].mean((0,1,2)))
    if fit: return torch.stack(fit,dim=1).double()
    return {k:torch.stack(v).mean(0).cpu() for k,v in totals.items()}

def generate(prefix,n,off,items,selected):
    # Batch only requests with equal context and question lengths.
    batch=len(items)
    end=S+C*off
    cache=DynamicCache()
    ids=torch.tensor([r['ids'] for r in items],device=device)
    idx=torch.tensor([[i for j in chunks for i in range(S+C*j,S+C*(j+1))] for chunks in selected],
                     device=device,dtype=torch.long)
    for i,pair in enumerate(prefix):
        def subset(t):
            if len(selected[0])==off: return t.expand(batch,-1,-1,-1)
            retrieved=t[0].index_select(1,idx.flatten()).view(t.size(1),batch,-1,t.size(-1)).transpose(0,1)
            return torch.cat((t[:,:,:S].expand(batch,-1,-1,-1),retrieved,
                              t[:,:,end:].expand(batch,-1,-1,-1)),2)
        cache.update(*(subset(t) for t in pair),i)
    pos=n
    outputs=[[] for _ in items]
    done=set()
    for _ in range(items[0]["limit"]):
        state=forward(ids,cache,pos)
        pos+=ids.size(1)
        ids=state.logits[:,-1].argmax(-1,keepdim=True)
        for i,x in enumerate(ids[:,0].tolist()):
            if x in tok.all_special_ids: done.add(i)
            elif i not in done: outputs[i].append(x)
        if len(done)==batch: break
    return [tok.decode(v).strip().lower().rstrip('.') for v in outputs]

def prepare(q):
    text=q['question']
    msg=tok(text+'<|im_end|>\n<|im_start|>assistant\n',add_special_tokens=False,return_offsets_mapping=True)
    spans=[m.span() for m in re.finditer(r"\b[A-Z][a-z]+\b",text) if m.start()>0]
    focus=[i for i,(a,b) in enumerate(msg.offset_mapping) if any(a<y and b>x for x,y in spans)]
    return dict(q,ids=msg.input_ids,focus=focus or list(range(len(msg.input_ids))),
                limit=20 if q['id'].startswith('conv-') else 8)

def banks_for(prefix,n):
    count=(n-S-W)//C
    keep=max(0,(max(2048,n//10)-2*count-(n-count*C)-8*C)//C)
    off=count-keep
    assert off>=8
    banks=[]
    for k,_ in prefix:
        x=k[0,:,S:S+off*C].reshape(k.size(1),off,C,k.size(-1))
        avg=x.float().mean(2,keepdim=True).to(k.dtype)
        top=x.float().norm(dim=-1).argsort(dim=-1,descending=True,stable=True)[...,:3]
        banks.append(dict(exact=x,mean=avg,labels=torch.cat([avg,x.gather(2,top[...,None].expand(*top.shape,x.size(-1)))],2)))
    return banks,off

def fit_set(records):
    total=None
    for rec in records:
        prefix=prefill(rec['history'])
        n=prefix[0][0].size(2)
        banks,off=banks_for(prefix,n)
        for i,q in enumerate(rec['qs']):
            v=rank(prefix,banks,off,n,prepare(q))
            total=v if total is None else torch.logaddexp(total,v)
            if (i+1)%50==0: print('Calibration',rec['id'],i+1,flush=True)
        print('Fitted',rec['id'],len(rec['qs']),flush=True)
        del banks,prefix
    correction=(total[0:1]-total[1:]).float()
    assert torch.isfinite(correction).all()
    return correction

def quality(pred,q):
    if q['limit']==8: return float(pred==q['gold'])
    a,b=[re.findall(r"\w+",t.casefold()) for t in (pred,q['gold'])]
    return 2*sum((Counter(a)&Counter(b)).values())/max(1,len(a)+len(b))

def evaluate(prefix,banks,off,n,q,scale,idx,evidence):
    scores=rank(prefix,banks,off,n,q,scale=scale)
    truth=rank(prefix,banks,off,n,q,full=True)['oracle']
    scores['oracle']=truth
    mu=float(truth.sum())
    assert 0<mu<1.00001 and all(torch.isfinite(s).all() for s in scores.values())
    oracle=truth.argsort(descending=True,stable=True)[:4].tolist()
    orders={name:s.argsort(descending=True,stable=True)[:8].tolist() for name,s in scores.items()}
    orders['recent']=list(range(off-1,off-9,-1))
    for seed in range(3): orders['random'+str(seed)]=random.Random(1000*seed+idx).sample(range(off),8)
    sels={'never':[],'full':list(range(off))}
    sels.update({name:ids[:4] for name,ids in orders.items() if not name.startswith('random')})
    # Decode unique visible sets once per question, in equal-length batches.
    answers={}
    for group in ([()], [tuple(range(off))],list(dict.fromkeys(tuple(sorted(ids)) for ids in sels.values() if len(ids)==4))):
        answers.update(zip(group,generate(prefix,n,off,[q]*len(group),group),strict=True))
    stats={}
    for name,ids in orders.items():
        four=ids[:4]
        result=dict(top=four,mass4=float(truth[four].sum()/mu),mass8=float(truth[ids].sum()/mu),
                    overlap=len(set(oracle)&set(four))/4,hit=evidence in four if evidence is not None else None)
        if name in scores:
            # M5 changes the ranking only. Its gate always uses all-token M2.
            est=float(scores[name.replace('M5','M2')].sum())
            result.update(estimate=est,label_error=est-float(scores['M6'].sum()),
                          probe_shift=float(scores['M6'].sum())-mu)
        stats[name]=result
    for name,ids in sels.items():
        ans=answers[tuple(sorted(ids))]
        stats.setdefault(name,{}).update(answer=ans,quality=quality(ans,q))
    return dict(id=q['id'],category=q['category'],question=q['question'],gold=q['gold'],true_mu=mu,
                n=n,off=off,evidence=evidence,methods=stats)

def run_set(dataset,cal,dev):
    assert not {r['id'] for r in cal}&{r['id'] for r in dev}
    assert not {q['question'] for r in cal for q in r['qs']}&{q['question'] for r in dev for q in r['qs']}
    scale=fit_set(cal)
    config=dict(dataset=dataset,model='Qwen2.5-0.5B-Instruct',torch=torch.__version__,transformers=transformers.__version__,
                device=device,calibration=[q['id'] for r in cal for q in r['qs']],dev=[q['id'] for r in dev for q in r['qs']],
                log_scales=dict(M1=scale[0].tolist(),M2=scale[1].tolist()))
    (root/(dataset+'-fit.json')).write_text(json.dumps(config,indent=2))
    rows=[]
    for rec in dev:
        evidence=None
        short=None
        if 'short' in rec:
            q=prepare(rec['qs'][0])
            brief=prefill(rec['short'])
            short=generate(brief,brief[0][0].size(2),0,[q],[[]])[0]
            del brief
        prefix=prefill(rec['history'])
        n=prefix[0][0].size(2)
        banks,off=banks_for(prefix,n)
        if 'span' in rec:
            assert 8000<=n<=16000
            pos=tok(rec['history'],add_special_tokens=False,return_offsets_mapping=True).offset_mapping
            a,b=rec['span']
            evidence=(next(i for i,(x,y) in enumerate(pos) if y>a)-S)//C
            assert 0<=evidence<off and pos[S+off*C][0]>b
        for raw in rec['qs']:
            item=prepare(raw)
            assert n+len(item['ids'])+item['limit']<model.config.max_position_embeddings
            row=evaluate(prefix,banks,off,n,item,scale,len(rows),evidence)
            row.update(history=rec['id'],short_prediction=short,short_ok=short==item['gold'] if short is not None else None)
            rows.append(row)
            if len(rows)%5==0: print(dataset,'evaluated',len(rows),flush=True)
        del prefix,banks
        (root/(dataset+'.json')).write_text(json.dumps(rows,allow_nan=False))
    return rows
