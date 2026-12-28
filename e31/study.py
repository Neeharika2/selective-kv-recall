"""E3.1 • fixed-history chunk selection study for Qwen2.5-0.5B-Instruct."""
import json, math, random, time, os, hashlib
from pathlib import Path
from collections import defaultdict
from statistics import mean
import torch, transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

torch.set_grad_enabled(False)
torch.set_num_threads(4)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
root = Path(os.environ.get('E31_OUT','.'))
root.mkdir(parents=True,exist_ok=True)
model_dir = os.environ.get('E31_MODEL') or str(next(Path('/kaggle/input').rglob('config.json')).parent)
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
methods=['M1','M2','M5','M6','M7','M8','M9','M10','M11','M12','oracle','recent','random']
# Equivalent key vector count for storage relative to one chunk of all-layer KV.
cfg=model.config
vec=cfg.hidden_size/(cfg.num_hidden_layers*cfg.num_key_value_heads*cfg.head_dim) if getattr(cfg,'head_dim',None) else cfg.num_attention_heads/(cfg.num_hidden_layers*cfg.num_key_value_heads)
widths=dict(M1=1,M2=4,M5=4,M6=64,M7=1,M8=1,M9=1,M10=1,M11=vec,M12=1+vec)

def sketches(x):
    avg=x.float().mean(2,keepdim=True).to(x.dtype)
    idx=x.float().norm(dim=-1).argsort(dim=-1,descending=True,stable=True)[...,:3]
    top=x.gather(2,idx[...,None].expand(*idx.shape,x.size(-1)))
    return dict(M1=avg,M2=torch.cat([avg,top],2),M6=x)

def embed(ids):
    # Independent forward passes, no cross-chunk context or retrieval targets.
    out=model.model(ids,use_cache=False,output_hidden_states=True)
    return out.hidden_states[cfg.num_hidden_layers//2].float().mean(1).to(model.dtype)

def semantic_index(history,off):
    chunks=torch.tensor(encode(history)[S:S+C*off],device=device).view(off,C)
    return torch.cat([embed(batch) for batch in chunks.split(8)])

def semantic_scores(index,text):
    content=text.split(' Reply')[0]
    query=embed(torch.tensor([encode(content)],device=device))
    return torch.nn.functional.cosine_similarity(query.float(),index.float(),dim=-1).cpu()

def zscore(v):
    return (v-v.mean())/v.std(unbiased=False).clamp_min(1e-8)

def score_layer(q,visible,bank,focus,last,full):
    # For every head and message token calculate the exact visible denominator.
    h,g,m,d=q.shape
    q=q.float().reshape(h,g*m,d)/math.sqrt(d)
    logits=(q@visible.float().transpose(1,2)).view(h,g,m,-1)
    logits[...,-m:].masked_fill_(torch.ones(m,m,device=device,dtype=torch.bool).triu(1),-torch.inf)
    denom=logits.logsumexp(-1,keepdim=True)
    scores={}
    for method in (['M6'] if full else bank):
        keys=bank[method]
        count,width=keys.shape[1:3]
        old=(q@keys.float().flatten(1,2).transpose(1,2)).reshape(h,g,m,count,width)
        mass=old.logsumexp(-1)+math.log(C/width)
        shares=(mass-torch.logaddexp(denom,mass.logsumexp(-1,keepdim=True))).exp()
        scores['oracle' if full else method]=shares.mean((0,1,2))
        if method=='M1':
            per_head=shares[:,:,focus].mean(2).flatten(0,1)
            scores['M7']=per_head.mean(0)
            scores['M8']=shares[:,:,last].mean((0,1))
            # Within each layer, select the quarter of heads with the most
            # concentrated distribution over old chunks. No fitted parameters.
            p=per_head/per_head.sum(-1,keepdim=True).clamp_min(1e-20)
            entropy=-(p*p.clamp_min(1e-20).log()).sum(-1)
            entropy[per_head.sum(-1)<=1e-20]=torch.inf
            ids=entropy.argsort(stable=True)[:math.ceil(len(p)/4)]
            scores['M10']=per_head[ids].mean(0)
        if method=='M2':
            scores['M5']=shares[:,:,focus].mean((0,1,2))
    return scores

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
    for x,layer,bank in zip(raw,past.layers,banks,strict=True):
        k=layer.keys
        _,h,_,d=k.shape
        x=x.view(1,ids.size(1),-1,d).transpose(1,2)
        a,b=x.chunk(2,-1)
        q=(x*cos[:,None]+torch.cat((-b,a),-1)*sin[:,None]).reshape(h,-1,ids.size(1),d)
        # Full queries already saw old keys. Remove those keys from denominator
        # here because the scoring function adds their exact mass once.
        vis=torch.cat((k[:,:,:S],k[:,:,end:]),2) if full else k
        for tag,score in score_layer(q,vis[0],bank,item['focus'],item['last'],full).items():
            totals[tag].append(score)
    if not full:
        third=len(banks)//3
        totals['M9']=totals['M7'][third:2*third]
    return {key:torch.stack(value).mean(0).cpu() for key,value in totals.items()}

def selections(prefix,banks,n,off,item,index,semantic):
    evidence=[]
    end=S+off*C
    for a,b in item['spans']:
        assert a>=S and (b<end or a>=end)
        if b<end: evidence.extend(range((a-S)//C,(b-S)//C+1))
    assert bool(evidence)==(item['kind'] in ('old','both'))
    scores=rank(prefix,banks,off,n,item,False)
    scores['M11']=semantic_scores(semantic,item['question'])
    scores['M12']=(zscore(scores['M7'])+zscore(scores['M11']))/2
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
                        mu=float(scores[tag].sum()) if tag in scores and tag not in ("M11","M12") else None)
    stats.update(never=dict(top=[]),full=dict(top=list(range(off))))
    return dict(question=item['question'],kind=item['kind'],gold=item['gold'],evidence=evidence,
                true_mu=float(true.sum()),methods=stats)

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
    study=f"e31-{seed}"
    history,qs=data(seed)
    if smoke:
        study+='-smoke'
        qs=[qs[i] for i in (0,40,70,90)]
    n=len(encode(history))
    count=(n-S-W)//C
    off=count-max(0,(max(2048,n//10)-2*count-(n-count*C)-8*C)//C)
    print(study,n,off,len(qs),flush=True)
    prefix=prefill(history)
    semantic=semantic_index(history,off)
    banks=[sketches(k[0,:,S:S+off*C].reshape(k.size(1),off,C,k.size(-1))) for k,v in prefix]
    report=dict(seed=seed,study=study,n=n,off=off,device=device,torch=torch.__version__,transformers=transformers.__version__,
                model='Qwen2.5-0.5B-Instruct',widths=widths,rows=[])
    path=root/(study+'.json')
    def save():
        temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(report,indent=1,allow_nan=False))
        temp.replace(path)
    rows=report['rows']
    for i,item in enumerate(qs):
        rows.append(selections(prefix,banks,n,off,item,i,semantic))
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
