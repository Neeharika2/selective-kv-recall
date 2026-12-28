"""E3.2 • fixed-history chunk selection study for Qwen2.5-0.5B-Instruct."""
import json, math, random, time, os, hashlib
from pathlib import Path
from collections import defaultdict
from statistics import mean
import torch, transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

torch.set_grad_enabled(False)
torch.set_num_threads(4)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
root = Path(os.environ.get('E32_OUT','.'))
root.mkdir(parents=True,exist_ok=True)
model_dir = os.environ.get('E32_MODEL') or str(next(Path('/kaggle/input').rglob('config.json')).parent)
tok = AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,attn_implementation='sdpa',
    torch_dtype=torch.float16 if device=='cuda' else torch.float32).eval().to(device)
assert model.config.model_type=='qwen2'
print('Device',device,torch.__version__,transformers.__version__,flush=True)
C,S,W,K=64,4,256,4
def encode(s):
    return tok.encode(s,add_special_tokens=False)
def data(seed):
    colors = 'red blue green yellow purple orange black white pink brown'.split()
    names = 'Ada Ben Cal Dan Eli Fay Gus Hal Ivy Jan'.split()
    history = "<|im_start|>system\nAnswer with the exact color only.<|im_end|>\n<|im_start|>user\nRecords:\n"
    if seed is not None:
        names += 'Kim Leo Mia Ned Ola Pam Ray Sue Tom Uma Val Wes Zoe Amy Bob Eve Ian Joe Kai Liz Max Nia Pat Sam Ted Ann Bea Cam Dee Ed'.split()
        recent = 'Alex Beth Carl Dora Eric Finn Gail Hugo Iris Jack Kara Liam Mona Neil Otto Paul Rose Seth Tina Vera Will Yara Zack Ava Bill Chad Dana Ella Fred Gina'.split()
        history = history.replace('exact color only','requested color or colors only, in order')
        rng=random.Random(seed)
        rng.shuffle(names)
        rng.shuffle(recent)
        colors=colors*7
        rng.shuffle(colors)
    facts={}
    def fact(i,name):
        nonlocal history
        text=f"{name}'s secret color is {colors[i]}.\n"
        start=len(encode(history))
        history+=text
        facts[name]=(colors[i],start,len(encode(history))-1)
    for i in range(320):
        stride=5
        if i<200 and i%stride==0:
            fact(i//stride,names[i//stride])
        history+=f"Log entry {i}: The library opens in the morning and closes at sunset.\n"
    if seed is not None:
        for j,name in enumerate(recent):
            fact(40+j,name)
    qs=[]
    def add(kind,text,entities,gold):
        q=tok(text+"<|im_end|>\n<|im_start|>assistant\n",add_special_tokens=False,return_offsets_mapping=True)
        spans=[(text.index(name),text.index(name)+len(name)) for name in entities]
        focus=[i for i,(a,b) in enumerate(q.offset_mapping) if any(a<y and b>x for x,y in spans)]
        assert focus
        # Last content token before question mark or period, excluding answer instructions.
        boundary = text.index(" Reply")-1
        last=max(i for i,(a,b) in enumerate(q.offset_mapping) if a<boundary and b>a)
        qs.append(dict(kind=kind,question=text,gold=gold,ids=q.input_ids,focus=focus,last=last,
                       spans=[facts[name][1:] for name in entities if name in facts]))
    for name in names + recent:
        add('old' if name in names else 'resident',f"What is {name}'s secret color? Reply with one word.",[name],facts[name][0])
    if seed is not None:
        for a,b in zip(rng.sample(names,20),rng.sample(recent,20)):
            add('both',f"What are {a}'s and {b}'s secret colors? Reply only with two color words in order separated by a space.",[a,b],facts[a][0]+' '+facts[b][0])
        for color in dict.fromkeys(colors):
            add('independent',f"Repeat the word {color}. Reply with one word.",[color],color)
    return history,qs

def prefill(history):
    ids=torch.tensor([encode(history)],device=device)
    cache=DynamicCache()
    for part in ids.split(256,1):
        model.model(part,past_key_values=cache,use_cache=True)
    return [(l.keys,l.values) for l in cache.layers]

SEEDS = (101, 202, 303)

# The benchmark keeps full KV for references. Index counts describe each
# standalone selector, not the memory footprint of running all methods together.
methods=['M2','M5','M6','M13','M14','M15','M16','M17','M18','oracle','recent','random']
def pack(x,bits):
    """Per-token, per-KV-head symmetric quantization with FP16 scales."""
    limit=(1<<(bits-1))-1
    scale=(x.float().abs().amax(-1,keepdim=True)/limit).clamp_min(2**-24).half()
    codes=(x.float()/scale.float()).round().clamp(-limit,limit).to(torch.int8)
    if bits==8: return codes,scale
    assert bits==4 and x.size(-1)%2==0
    u=(codes+7).byte()
    return (u[...,::2] | (u[...,1::2]<<4)),scale

def unpack(pair):
    codes,scale=pair
    if codes.dtype==torch.uint8:
        codes=torch.stack([codes&15,codes>>4],-1).flatten(-2).to(torch.int8)-7
    return codes.float()*scale.float()

def project(x,idx):
    shape=[len(idx)]+[1]*(x.ndim-2)+[idx.size(1)]
    return x.gather(-1,idx.long().view(shape).expand(*x.shape[:-1],idx.size(1)))

def build(prefix,off):
    banks=[]
    strength=[]
    for k,_ in prefix:
        x=k[0,:,S:S+off*C].reshape(k.size(1),off,C,k.size(-1))
        assert x.size(-1)==64
        f=x.float()
        avg=f.mean(2,keepdim=True)
        top=f.norm(dim=-1).argsort(dim=-1,descending=True,stable=True)[...,:3]
        labels=torch.cat([avg.to(x.dtype),x.gather(2,top[...,None].expand(*top.shape,64))],2)
        # Choose dimensions and layer/head pairs from the history alone.
        order=f.var((1,2),unbiased=False).argsort(descending=True,stable=True).byte()
        strength.append(avg.var(1,unbiased=False).sum((-1,-2))/f.var((1,2),unbiased=False).sum(-1).clamp_min(1e-12))
        small,wide=order[:,:12].contiguous(),order[:,:32].contiguous()
        banks.append(dict(exact=x,labels=labels,q8=pack(x,8),q4=pack(x,4),
                          dim=small,reduced=project(x,small),wide=wide,combo=pack(project(x,wide),4)))
    strength=torch.stack(strength)
    active=strength.flatten().argsort(descending=True,stable=True)[:9].cpu().tolist()
    for i,bank in enumerate(banks):
        bank['heads']=[h for h in range(strength.size(1)) if i*strength.size(1)+h in active]
    return banks

def storage(banks):
    # FP16 reference sizes, including scales, coordinate indices and head IDs.
    kv=sum(b['exact'].numel()*4 for b in banks)
    def packed(pair): return sum(t.nbytes for t in pair)
    labels=sum(b['labels'].numel()*2 for b in banks)
    sizes=dict(M2=labels,M5=labels,M6=kv//2,
        M13=sum(packed(b['q8']) for b in banks),M14=sum(packed(b['q4']) for b in banks),
        M15=sum(2*b['reduced'].numel()+b['dim'].nbytes for b in banks),
        M16=sum(len(b['heads'])*(2*b['exact'][0].numel()+2) for b in banks),
        M17=labels,M18=sum(packed(b['combo'])+b['wide'].nbytes for b in banks))
    return dict(fp16_offloaded_kv_bytes=kv,index_bytes=sizes,
                shortlist_bytes=8*kv//(2*banks[0]['exact'].size(1)))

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

def layer_scores(q,vis,b,focus,full):
    den=denominator(q,vis)
    def score(query,keys):
        return share(chunk_mass(query,keys),den).mean((0,1,2))
    if full: return {'oracle':score(q,b['exact'])}
    approx=share(chunk_mass(q,b['labels']),den)
    out=dict(M2=approx.mean((0,1,2)),M5=approx[:,:,focus].mean((0,1,2)),
             M6=score(q,b['exact']),M13=score(q,unpack(b['q8'])),
             M14=score(q,unpack(b['q4'])),M15=score(project(q,b['dim']),b['reduced']),
             M18=score(project(q,b['wide']),unpack(b['combo'])))
    if b['heads']:
        ids=b['heads']
        # Each chosen KV head includes every associated query head.
        part=share(chunk_mass(q[ids],b['exact'][ids]),den[ids])
        out['M16']=part.mean((1,2))
    return out

def rerank(probes,banks,shortlist):
    # Only these eight chunks use exact old keys. Other chunks retain label
    # estimates in the normalization. No M6 or oracle scores enter this path.
    scores=[]
    for (q,vis),b in zip(probes,banks,strict=True):
        mass=chunk_mass(q,b['labels'])
        mass[...,shortlist]=chunk_mass(q,b['exact'].index_select(1,shortlist))
        scores.append(share(mass,denominator(q,vis))[...,shortlist].mean((0,1,2)))
    return torch.stack(scores).mean(0)

def forward(ids,past,n):
    pos=torch.arange(n,n+ids.size(1),device=device)[None,:]
    return model(ids,past_key_values=past,position_ids=pos,use_cache=True,logits_to_keep=1)

def rank(prefix,banks,off,n,item,full):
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
    probes=[]
    for x,layer,bank in zip(raw,past.layers,banks,strict=True):
        k=layer.keys
        _,h,_,d=k.shape
        x=x.view(1,ids.size(1),-1,d).transpose(1,2)
        a,b=x.chunk(2,-1)
        q=(x*cos[:,None]+torch.cat((-b,a),-1)*sin[:,None]).reshape(h,-1,ids.size(1),d)
        # Full queries already saw old keys. Remove those keys from denominator
        # here because the scoring function adds their exact mass once.
        vis=torch.cat((k[:,:,:S],k[:,:,end:]),2) if full else k
        q=q.float()/math.sqrt(d)
        if not full: probes.append((q,vis[0]))
        for tag,score in layer_scores(q,vis[0],bank,item['focus'],full).items():
            totals[tag].append(score)
    scores={k:torch.stack(v).mean(0) for k,v in totals.items() if k!='M16'}
    if not full:
        scores['M16']=torch.cat(totals['M16']).mean(0)
        shortlist=scores['M5'].argsort(descending=True,stable=True)[:8]
        short_scores=rerank(probes,banks,shortlist)
        scores['M17']=torch.full_like(scores['M5'],-1.)
        scores['M17'][shortlist]=short_scores
    return {k:v.cpu() for k,v in scores.items()}

def selections(prefix,banks,n,off,item,index):
    evidence=[]
    end=S+off*C
    for a,b in item['spans']:
        assert a>=S and (b<end or a>=end)
        if b<end: evidence.extend(range((a-S)//C,(b-S)//C+1))
    assert bool(evidence)==(item['kind'] in ('old','both'))
    scores=rank(prefix,banks,off,n,item,False)
    scores.update(rank(prefix,banks,off,n,item,True))
    true=scores['oracle']
    assert 0<true.sum()<=1.00001
    stats={}
    for tag in methods:
        if tag=='random': ids=random.Random(index).sample(range(off),K)
        elif tag=='recent': ids=list(range(off-K,off))
        else: ids=scores[tag].argsort(descending=True,stable=True)[:K].tolist()
        stats[tag]=dict(top=ids,hit=evidence[0] in ids if evidence else None,
                        all_chunks=set(evidence)<=set(ids) if evidence else None,
                        mass=float(true[ids].sum()/true.sum()),
                        mu=float(scores[tag].sum()) if tag in scores and tag not in ("M17",) else None)
    stats.update(never=dict(top=[]),full=dict(top=list(range(off))))
    shortlist=scores['M5'].argsort(descending=True,stable=True)[:8].tolist()
    assert set(stats['M17']['top'])<=set(shortlist)
    for tag in methods:
        stats[tag]['overlap6']=len(set(stats[tag]['top'])&set(stats['M6']['top']))/K
    return dict(question=item['question'],kind=item['kind'],gold=item['gold'],evidence=evidence,
                shortlist=shortlist,true_mu=float(true.sum()),methods=stats)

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
    for _ in range(16 if items[0]["kind"]=="both" else 6):
        state=forward(ids,cache,pos)
        pos+=ids.size(1)
        ids=state.logits[:,-1].argmax(-1,keepdim=True)
        for i,x in enumerate(ids[:,0].tolist()):
            if x in tok.all_special_ids: done.add(i)
            elif i not in done: outputs[i].append(x)
        if len(done)==batch: break
    return [tok.decode(v).strip().lower().rstrip('.') for v in outputs]

def run(seed,smoke=False):
    study=f"e32-{seed}"
    history,qs=data(seed)
    if smoke:
        study+='-smoke'
        qs=[qs[i] for i in (0,40,70,90)]
    n=len(encode(history))
    count=(n-S-W)//C
    off=count-max(0,(max(2048,n//10)-2*count-(n-count*C)-8*C)//C)
    print(study,n,off,len(qs),flush=True)
    prefix=prefill(history)
    banks=build(prefix,off)
    report=dict(seed=seed,study=study,n=n,off=off,device=device,torch=torch.__version__,transformers=transformers.__version__,
                model='Qwen2.5-0.5B-Instruct',storage=storage(banks),rows=[])
    path=root/(study+'.json')
    def save():
        temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(report,indent=1,allow_nan=False))
        temp.replace(path)
    rows=report['rows']
    for i,item in enumerate(qs):
        rows.append(selections(prefix,banks,n,off,item,i))
        if (i+1)%10==0:
            save()
            print('Ranked',i+1,flush=True)
    groups=defaultdict(list)
    for i,row in enumerate(rows):
        by_set=defaultdict(list)
        for method,stat in row['methods'].items():
            by_set[tuple(sorted(stat['top']))].append(method)
        for chunks,tags in by_set.items():
            groups[len(qs[i]['ids']),len(chunks),row['kind']=='both'].append((i,chunks,tags))
    for (length,size,is_pair),tasks in sorted(groups.items()):
        batch=4 if size==off else (12 if device=='cpu' else 16)
        for j in range(0,len(tasks),batch):
            block=tasks[j:j+batch]
            answers=generate(prefix,n,off,[qs[i] for i,_,_ in block],[chunks for _,chunks,_ in block])
            for (i,_,tags),answer in zip(block,answers):
                for tag in tags: rows[i]['methods'][tag]['answer']=answer
            save()
        print('Decoded',length,size,len(tasks),flush=True)
        save()
    return report
