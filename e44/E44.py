# %%
import csv, json, math, os, random, re, time, shutil
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
import torch, transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

torch.set_grad_enabled(False)
if not torch.cuda.is_available():
    raise RuntimeError('Select GPU T4 x2 and start a new session.')
device='cuda:0'
root=Path('/kaggle/working/e44')
root.mkdir(exist_ok=True,parents=True)
paths=[]
for path in Path('/kaggle/input').rglob('config.json'):
    cfg=json.loads(path.read_text())
    if (cfg.get('model_type'),cfg.get('hidden_size'),cfg.get('num_hidden_layers'))==('qwen3',2560,36):
        paths.append(path.parent)
assert len(paths)==1, f'Attach just one Qwen3-4B model. Matching paths: {paths}'
model_dir=paths[0]
tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,
    dtype=torch.float16,attn_implementation='sdpa').eval().to(device)
assert model.config.model_type=='qwen3'
assert model.config.num_key_value_heads==8 and model.config.head_dim==128
print(torch.cuda.get_device_name(0),torch.__version__,transformers.__version__,model_dir)
print('Allocated after load (MiB)',round(torch.cuda.memory_allocated()/2**20))


# %%
# Preserve E4.3's cached history. Derive the assistant prefix from Qwen3's template.
marker='E44_USER_CONTENT'
template=tok.apply_chat_template([{'role':'user','content':marker}],tokenize=False,
                                 add_generation_prompt=True,enable_thinking=False)
suffix=template.split(marker,1)[1]
assert '<think>' in suffix and '</think>' in suffix, repr(suffix)
print('Non-thinking suffix',repr(suffix))
def prepare(q):
    ids=encode(q['question']+suffix)
    return dict(q,ids=ids,limit=32)

def check_prompt(rec):
    system,body=rec['history'].removeprefix('<|im_start|>system\n').split('<|im_end|>\n<|im_start|>user\n',1)
    q=rec['qs'][0]
    text=tok.apply_chat_template([dict(role='system',content=system),
        dict(role='user',content=body+q['question'])],tokenize=False,
        add_generation_prompt=True,enable_thinking=False)
    assert encode(text)==encode(rec['history'])+prepare(q)['ids']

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
    # Capture normalized queries before RoPE. Cached keys already include normalization and RoPE.
    end=S+off*C
    past=DynamicCache()
    for i,(k,v) in enumerate(prefix):
        def keep(t):
            return t if full else torch.cat((t[:,:,:S],t[:,:,end:]),2)
        past.update(keep(k),keep(v),i)
    ids=torch.tensor([item['ids']],device=device)
    m=ids.size(1)
    pos=torch.arange(n,n+m,device=device)[None]
    cos,sin=model.model.rotary_emb(prefix[0][0],pos)
    raw=[]
    hooks=[layer.self_attn.q_norm.register_forward_hook(lambda mod,args,out:raw.append(out))
           for layer in model.model.layers]
    try:
        forward(ids,past,n)
    finally:
        for hook in hooks: hook.remove()
    scores=[]
    fit=[]
    for i,(x,layer,bank) in enumerate(zip(raw,past.layers,banks,strict=True)):
        k=layer.keys
        _,h,_,d=k.shape
        assert x.shape==(1,m,model.config.num_attention_heads,d)
        x=x.transpose(1,2)
        a,b=x.chunk(2,-1)
        q=(x*cos[:,None]+torch.cat((-b,a),-1)*sin[:,None]).reshape(h,-1,m,d)
        q=q.float()*model.model.layers[i].self_attn.scaling
        if full:
            vis=torch.cat((k[:,:,:S],k[:,:,end:]),2)
            mass=chunk_mass(q,bank['exact'])
        else:
            vis=k
            mass=chunk_mass(q,bank['labels'])
            if scale is None:
                exact=chunk_mass(q,bank['exact'])
                fit.append(torch.stack([t.logsumexp((1,2,3)) for t in (exact,mass)]))
                continue
            mass=mass+scale[i,:,None,None,None]
        scores.append(share(mass,denominator(q,vis[0])).mean((0,1,2)))
    if fit: return torch.stack(fit,dim=1).double()
    return torch.stack(scores).mean(0).cpu()

def fit_set(records):
    total=None
    for i,rec in enumerate(records):
        check_prompt(rec)
        prefix=prefill(rec['history'])
        n=prefix[0][0].size(2)
        banks,off=banks_for(prefix,n)
        v=rank(prefix,banks,off,n,prepare(rec['qs'][0]))
        total=v if total is None else torch.logaddexp(total,v)
        del banks,prefix
        if (i+1)%5==0: print('Calibration',i+1,'of',len(records),flush=True)
    scale=(total[0]-total[1]).float()
    assert torch.isfinite(scale).all()
    return scale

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
        logits=state.logits[:,-1]
        if not torch.isfinite(logits).all(): raise FloatingPointError('Nonfinite Qwen3 logits')
        ids=logits.argmax(-1,keepdim=True)
        for i,x in enumerate(ids[:,0].tolist()):
            if x in tok.all_special_ids: done.add(i)
            elif i not in done: outputs[i].append(x)
        if len(done)==batch: break
    return [dict(tokens=v,raw=tok.decode(v),stop='special_token' if i in done else 'limit')
            for i,v in enumerate(outputs)]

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



# %%
def custom(seed,index):
    rng=random.Random(seed*100000+index)
    words='Birch Brook Cedar Cloud Dawn Delta Fern Flint Frost Glen Lake Maple Mist Oak Pearl Pine Reed Ridge Rose Sage Snow Spring Stone Vale West Wind'.split()
    # Sample unique project pairs across calibration and evaluation.
    pairs=[a+' '+b for a in words for b in words if a!=b]
    random.Random(42).shuffle(pairs)
    offset=4*(index+100*seed)
    names=pairs[offset:offset+4]
    topics=[n+' '+suffix for suffix in ('Park','Port') for n in names]
    sites=rng.sample('amber bronze coral jade lilac olive ruby silver teal violet azure ivory beige crimson'.split(),8)
    codes=rng.sample(range(1000,9990,10),4)
    codes+= [x+1 for x in codes]
    header="<|im_start|>system\nRead the project notes. Answer with the requested value only.<|im_end|>\n<|im_start|>user\n"
    h=header
    target=rng.randrange(3)
    field='code' if index%2 else 'color'
    for i,topic in enumerate(topics):
        h+=f"Session {i+1}. Project {topic}.\n"
        for j in range(44):
            if j==6:
                record=f"Lea: The access code for {topic} is {codes[i]}. The badge color for {topic} is {sites[i]}.\n"
                if i==target:
                    start=len(h)
                    short=header+record
                    stop=start+len(record.rstrip())
                h+=record
            a=rng.choice(['chairs','maps','reports','lamps','tents','badges','plans','photos'])
            b=rng.choice(['south entrance','main office','north gate','meeting room','central hall'])
            h+=f"Sam: We checked the {a} at the {b} on day {j+1}.\nLea: I recorded the update in our notes.\n"
    question=f"What is the {'access code' if field=='code' else 'badge color'} for {topics[target]}?"
    gold=str(codes[target]) if field=='code' else sites[target]
    uid=f"custom-{seed}-{index}"
    return dict(id=uid,history=h,short=short,span=[start,stop],qs=[dict(id=uid,category=field,question=question,gold=gold)])

import shutil



colors=set('amber bronze coral jade lilac olive ruby silver teal violet azure ivory beige crimson'.split())

def single_value(text,category):
    words=re.findall(r'\b\w+\b',text.lower())
    found={w for w in words if (w in colors if category=='color' else re.fullmatch(r'\d{4}',w))}
    return next(iter(found)) if len(found)==1 else None

def grade(trace,q):
    custom_task=q['id'].startswith('custom-')
    result=dict(trace)
    for cap in ([8,32] if custom_task else [20]):
        text=tok.decode(trace['tokens'][:cap]).strip().lower().rstrip('.')
        result['answer'+str(cap)]=text
        result['limit'+str(cap)]=len(trace['tokens'])>=cap
        if custom_task:
            result['exact'+str(cap)]=int(text==q['gold'])
            result['value'+str(cap)]=int(single_value(text,q['category'])==q['gold'])
    assert custom_task
    return result



# %%
import hashlib,struct,re,random
from bisect import bisect_right
from collections import Counter

def sample(split,i):
    if split=='original':
        return custom(0,i)
    # Unused pair indices 200..399, disjoint from evaluation and calibration.
    rec=custom(0,50+i)
    q=rec['qs'][0]
    project=q['question'].split(' for ')[-1].rstrip('?')
    question_templates={
      'code':['Which PIN opens {}?', 'Give me the entry number for {}.', 'For {}, what is the access code?'],
      'color':['Which hue is on the badge at {}?', 'Tell me the badge colour of {}.', 'For {}, what color is the badge?']}
    q['question']=question_templates[q['category']][(i//2)%3].format(project)
    start,stop=rec['span']
    target_line=rec['history'][start:stop]
    lines=rec['history'].splitlines(keepends=True)
    rng=random.Random(4300+i)
    rebuilt=[]
    for line in lines:
        if line.startswith('Session '):
            name=line.split('Project ')[1].strip().rstrip('.')
            index=0
        if line.startswith('Lea: The access code'):
            continue
        if line.startswith('Sam:'):
            if index in (1,10,18,29,36,41):
                rebuilt.append(f'Lea: We discussed the schedule for {name} today.\n')
            index+=1
        rebuilt.append(line)
    # Relocate every record independently, including the distractor records.
    facts=[s for s in lines if s.startswith('Lea: The access code')]
    boundaries=[j for j,s in enumerate(rebuilt) if s.startswith('Session ')]
    assert len(facts)==len(boundaries)==8
    for j,line in reversed(list(zip(boundaries,facts))):
        rebuilt.insert(j+rng.randrange(5,70),line)
    rec['history']=''.join(rebuilt)
    a=rec['history'].index(target_line)
    rec['span']=[a,a+len(target_line)]
    return rec

def field_mask(text):
    code=bool(re.search(r'\b(code|pin|entry number)\b',text,re.I))
    color=bool(re.search(r'\b(colou?r|hue)\b',text,re.I))
    return int(code)+2*int(color)

def key(text):
    return hashlib.blake2b(text.lower().encode(),digest_size=8).digest()

entry=struct.Struct('<8sHHB')
def index_history(history,offsets,off):
    # One packed posting per name per line, no stored values or project strings.
    ends=[b for a,b in offsets]
    starts=[a for a,b in offsets]
    from bisect import bisect_left
    buf=bytearray()
    for line in re.finditer(r'[^\n]+',history):
        names=set(re.findall(r'(?=\b([A-Z][a-z]+ [A-Z][a-z]+ [A-Z][a-z]+)\b)',line.group()))
        if not names: continue
        first=max(0,(bisect_right(ends,line.start())-S)//C)
        last=min(off-1,(bisect_left(starts,line.end())-1-S)//C)
        if first<=last:
            for name in sorted(names):
                buf.extend(entry.pack(key(name),first,last,field_mask(line.group())))
    return bytes(buf)

def candidates(index,question,use_field):
    words=re.findall('[a-z]+',question.lower())
    lookup={key(' '.join(words[i:i+3])) for i in range(len(words)-2)}
    field=field_mask(question)
    hits=[(a,b) for h,a,b,m in entry.iter_unpack(index)
          if h in lookup and (not use_field or m&field)]
    return list(dict.fromkeys(c for a,b in reversed(hits) for c in range(a,b+1)))

def pick(hits,fallback):
    result=tuple(sorted(list(dict.fromkeys([*hits,*fallback]))[:4]))
    assert len(result)==4
    return result

def automatic(index,question,off,m2):
    names=candidates(index,question,False)
    tagged=candidates(index,question,True)
    recent=range(off-1,off-5,-1)
    choices={'name':pick(names,recent),'name_field':pick(tagged,recent)}
    if m2 is not None:
        choices.update(M2=pick([],m2),hybrid=pick(tagged,m2))
    return choices

def evidence_for(offsets,span,off):
    a,b=span
    evidence=sorted({(i-S)//C for i,(x,y) in enumerate(offsets) if y>a and x<b})
    assert 0<=evidence[0]<=evidence[-1]<off and len(evidence)<=4
    return evidence


# %%
baseline={'original': {'name': 98.0, 'name_field': 98.0, 'M2': 0.0, 'hybrid': 96.0, 'forced': 96.0, 'never': 0.0, 'full': 76.0}, 'fresh': {'name': 12.0, 'name_field': 68.0, 'M2': 2.0, 'hybrid': 72.0, 'forced': 72.0, 'never': 0.0, 'full': 48.0}}
def start_measure():
    if device.startswith('cuda'):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()

def finish_measure(start):
    if device.startswith('cuda'):
        torch.cuda.synchronize()
        peak=torch.cuda.max_memory_allocated()/2**20
    else:
        peak=None
    return round(1000*(time.perf_counter()-start),3),peak

def timed_decode(prefix,n,off,q,group):
    start=start_measure()
    trace=generate(prefix,n,off,[q],[group])[0]
    elapsed,peak=finish_measure(start)
    return dict(trace,decode_ms=elapsed,decode_peak_mib=peak,output_tokens=len(trace['tokens']))

import shutil
def evaluate(split,i):
    rec=sample(split,i)
    q=dict(prepare(rec['qs'][0]),limit=32)
    offsets=tok(rec['history'],add_special_tokens=False,return_offsets_mapping=True).offset_mapping
    n=len(offsets)
    assert n+len(q['ids'])+q['limit']<model.config.max_position_embeddings
    check_prompt(rec)
    start=start_measure()
    prefix=prefill(rec['history'])
    assert n==prefix[0][0].size(2)
    prefill_ms,prefill_peak=finish_measure(start)
    kv_bytes=sum(t.numel()*t.element_size() for pair in prefix for t in pair)
    start=start_measure()
    banks,off=banks_for(prefix,n)
    label_bytes=sum(b['labels'].numel()*b['labels'].element_size() for b in banks)
    removed_bytes=sum(b['exact'].numel()*b['exact'].element_size()*2 for b in banks)
    scores=rank(prefix,banks,off,n,q,scale=scale)
    assert torch.isfinite(scores).all()
    m2=scores.argsort(descending=True,stable=True)[:4].tolist()
    index=index_history(rec['history'],offsets,off)
    choices=automatic(index,q['question'],off,m2)
    selection_ms,selection_peak=finish_measure(start)
    del banks
    # Only the diagnostic reference and scoring below use annotated spans.
    evidence=evidence_for(offsets,rec['span'],off)
    choices['forced']=pick(evidence,m2)
    choices['never']=()
    choices['full']=tuple(range(off))
    # One timed decode per unique selection, preserving the same order as E4.3.
    results={g:timed_decode(prefix,n,off,q,g) for g in dict.fromkeys(choices.values())}
    costs={'name':len(index),'name_field':len(index),'M2':label_bytes,'hybrid':label_bytes+len(index)}
    return [dict(split=split,id=q['id'],question=q['question'],gold=q['gold'],category=q['category'],
            method=method,chunks=list(group),evidence=evidence,covered=set(evidence)<=set(group),
            same_as_forced=group==choices['forced'],off=off,n=n,index_bytes=costs.get(method),
            removed_kv_bytes=removed_bytes,prefill_ms=prefill_ms,prefill_peak_mib=prefill_peak,
            selection_ms=selection_ms,selection_peak_mib=selection_peak,full_kv_mib=kv_bytes/2**20,
            visible_kv_mib=kv_bytes*(n-C*(off-len(group)))/n/2**20,**grade(results[group],q)) for method,group in choices.items()]

def summarize(rows):
    paired={(r['id'],r['method']):r for r in rows}
    assert len(paired)==len(rows)
    summary=[]
    for split,m in dict.fromkeys((r['split'],r['method']) for r in rows):
        g=[r for r in rows if r['method']==m and r['split']==split]
        diffs=[r['value32']-paired[r['id'],'M2']['value32'] for r in g]
        def pct(k): return round(100*mean(int(r[k]) for r in g),2)
        summary.append(dict(split=split,method=m,n=len(g),covered_pct=pct('covered'),
            value_pct=pct('value32'),exact_pct=pct('exact32'),forced_set_pct=pct('same_as_forced'),
            wins_vs_M2=diffs.count(1),losses_vs_M2=diffs.count(-1),cap_pct=pct('limit32'),
            mean_index_bytes=mean(r['index_bytes'] for r in g) if g[0]['index_bytes'] is not None else None))
    return summary


def save(rows):
    summary=summarize(rows)
    for s in summary:
        g=[r for r in rows if r['split']==s['split'] and r['method']==s['method']]
        old=baseline[s['split']][s['method']]
        s.update(e43_pct=old,delta_pp=round(s['value_pct']-old,2),
            mean_decode_ms=round(mean(r['decode_ms'] for r in g),2),
            mean_tokens=round(mean(r['output_tokens'] for r in g),2),
            max_decode_peak_mib=max((r['decode_peak_mib'] or 0 for r in g)),
            **{k:round(mean(r[k] for r in g),2) for k in ['prefill_ms','selection_ms','full_kv_mib','visible_kv_mib']})
    (root/'rows.json').write_text(json.dumps(rows,allow_nan=False))
    (root/'environment.json').write_text(json.dumps(dict(model='Qwen3-4B',torch=torch.__version__,
        transformers=transformers.__version__,device=device,thinking=False,calibration_count=25,
        complete=len(rows)==700,log_scales=scale.tolist())))
    for name,data in [('answers',rows),('summary',summary)]:
        with (root/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print('Saved',shutil.make_archive(str(root.parent/'e44-results'),'zip',root),flush=True)
    return summary


# %%
cal=[custom(1,i) for i in range(25)]
assert len({r['id'] for r in cal})==25
scale=fit_set(cal)
print('Calibrated layers × KV heads',tuple(scale.shape))

# %%
import pandas as pd
from IPython.display import display
rows=[]
for split in ('original','fresh'):
    for i in range(50):
        rows.extend(evaluate(split,i))
        if i==0 or (i+1)%5==0:
            print(split,i+1,'of 50 | total rows',len(rows),flush=True)
            summary=save(rows)
    table=pd.DataFrame([s for s in summary if s['split']==split])
    display(table[['method','n','covered_pct','exact_pct','value_pct','e43_pct','delta_pp','cap_pct']])
    display(table[['method','mean_decode_ms','mean_tokens','max_decode_peak_mib','full_kv_mib','visible_kv_mib']])
assert len(rows)==700

# %%
df=pd.DataFrame(rows)
display(df.groupby(['split','method','category']).value32.mean().mul(100).unstack())
for split in ('original','fresh'):
    part=df[df.split==split]
    failures=part[(part.method=='hybrid') & (part.value32==0)]
    ids=[part.id.iloc[0]]+failures.id.head(2).tolist()
    with pd.option_context('display.max_colwidth',120):
        display(part[part.id.isin(ids)][['question','gold','method','evidence','chunks','covered','answer32','value32']])
print('Download /kaggle/working/e44-results.zip')