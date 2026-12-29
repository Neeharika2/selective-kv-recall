import hashlib
C,W,K=64,256,4          # chunk size, always-visible recent tokens, chunks brought back
CONDITIONS=['full','removed','random','evidence','recent_text']

def encode(s): return tok.encode(s,add_special_tokens=False)
layer_types=list(text_config.layer_types)
ATT=[i for i,t in enumerate(layer_types) if t=='full_attention']
LIN=[i for i,t in enumerate(layer_types) if t=='linear_attention']
assert ATT and LIN and len(ATT)+len(LIN)==len(layer_types)

def forward(ids,cache,pos,**kw):
    p=torch.arange(pos,pos+ids.size(1),device=device)[None]
    return model(input_ids=ids,past_key_values=cache,position_ids=p,use_cache=True,logits_to_keep=1,**kw).logits[:,-1]

def prefill(ids):
    cache,pos=DynamicCache(config=text_config),0
    for part in torch.tensor([ids],device=device).split(1024,1):
        forward(part,cache,pos); pos+=part.size(1)
    return cache

def view(cache,keep=None):
    """New cache: exact running-summary states, and only the chosen KV positions in attention layers."""
    new=DynamicCache(config=text_config)
    for i in ATT:
        k,v=cache.layers[i].keys,cache.layers[i].values
        if keep is not None: k,v=k.index_select(2,keep),v.index_select(2,keep)
        new.update(k.clone(),v.clone(),i)
    for i in LIN: new.layers[i]=copy.deepcopy(cache.layers[i])   # decoding edits these in place
    return new

def decode(cache,ids,pos,cap):
    ids=torch.tensor([ids],device=device); out=[]; stop='limit'
    for _ in range(cap):
        logits=forward(ids,cache,pos)
        if not torch.isfinite(logits).all(): raise FloatingPointError('Nonfinite logits')
        pos+=ids.size(1); ids=logits.argmax(-1,keepdim=True)
        if ids.item() in tok.all_special_ids: stop='end'; break
        out.append(ids.item())
    return tok.decode(out).strip(),stop,len(out)

def layout(history):
    """System message and user marker stay visible, then 64-token chunks, then the recent tail."""
    enc=tok(history,add_special_tokens=False,return_offsets_mapping=True)
    ids,off=enc['input_ids'],enc['offset_mapping']
    end=history.index('<|im_start|>user\n')+len('<|im_start|>user\n')
    s=next(i for i,(a,b) in enumerate(off) if a>=end)
    return ids,off,s,max(0,(len(ids)-s-W)//C)

def evidence_chunks(spans,off,s,n_chunks):
    hit=set()
    for a,b in spans:
        for i,(x,y) in enumerate(off):
            if x<b and y>a and s<=i<s+C*n_chunks: hit.add((i-s)//C)
    return sorted(hit)

def choose(uid,evidence,n_chunks):
    """Evidence and control sets have equal size and share their filler chunks."""
    rng=random.Random(int(hashlib.sha256(uid.encode()).hexdigest()[:8],16))
    pool=[j for j in range(n_chunks) if j not in evidence]
    rng.shuffle(pool)
    fill=pool[:max(0,K-len(evidence))]
    swap=pool[len(fill):len(fill)+len(evidence)]
    return sorted(evidence+fill),sorted(swap+fill)

def positions(chunks,s,n_chunks,n):
    keep=list(range(s))+[t for j in chunks for t in range(s+j*C,s+(j+1)*C)]+list(range(s+n_chunks*C,n))
    return torch.tensor(keep,device=device)

COLORS=set('amber bronze coral jade lilac olive ruby silver teal violet azure ivory beige crimson'.split())
def grade(task,q,text):
    if task=='locomo': return score(text,q['gold'],q['category'])
    w=re.findall(r'\b\w+\b',text.lower())
    found={x for x in w if (x in COLORS if q['category']=='color' else re.fullmatch(r'\d{4}',x))}
    return float(found=={q['gold']})

def run(items,on_save=lambda rows:None):
    rows,began=[],time.time()
    for number,item in enumerate(items):
        ids,off,s,m=layout(item['history']); n=len(ids)
        t=time.time(); full=prefill(ids); prefill_s=time.time()-t
        tail=ids[:s]+ids[s+m*C:]
        recent=prefill(tail)       # never saw the old text at all
        for q in item['qs']:
            ev=evidence_chunks(q['spans'],off,s,m)
            good,control=choose(q['id'],ev,m)
            locomo=item['task']=='locomo'
            prompt=encode((PROMPTS['short'].format(q['question']) if locomo else q['question'])+suffix)
            for cond in CONDITIONS:
                keep={'full':None,'removed':[], 'random':control,'evidence':good}.get(cond)
                if cond=='recent_text': cache,pos=view(recent),len(tail)
                else: cache,pos=view(full,None if keep is None else positions(keep,s,m,n)),n
                kv=sum(cache.layers[i].keys.nbytes+cache.layers[i].values.nbytes for i in ATT)
                text,stop,size=decode(cache,prompt,pos,CAP if locomo else 32)
                rows.append(dict(task=item['task'],history=item['id'],id=q['id'],
                    category=NAMES[q['category']] if locomo else q['category'],condition=cond,question=q['question'],
                    gold=q['gold'],answer=text,score=grade(item['task'],q,text),stop=stop,tokens=size,
                    history_tokens=n,chunks=keep,evidence=ev,old_evidence=bool(ev),visible_kv_mib=round(kv/2**20,2),
                    prefill_s=round(prefill_s,2)))
        del full,recent
        on_save(rows)
        if number<2 or number%5==4 or item['task']=='locomo':
            print(item['id'],'tokens',n,'prefill s',round(prefill_s,1),'responses',len(rows),'minutes',round((time.time()-began)/60,1),flush=True)
    return rows

def usable(rows,task):
    # Only questions whose evidence sits in the removed part can show the effect of recall.
    return [r for r in rows if r['task']==task and r['old_evidence'] and r['category']!='adversarial']

def summarize(rows):
    table=[]
    for task in ('synthetic','locomo'):
        for c in CONDITIONS:
            r=[x for x in usable(rows,task) if x['condition']==c]
            if r: table.append(dict(task=task,condition=c,n=len(r),score=round(100*mean(x['score'] for x in r),2),
                capped_pct=round(100*mean(x['stop']=='limit' for x in r),1),
                visible_kv_mib=round(mean(x['visible_kv_mib'] for x in r),1)))
    return table

def compare(rows):
    out=[]
    for task in ('synthetic','locomo'):
        r=usable(rows,task); ix={(x['id'],x['condition']):100*x['score'] for x in r}
        ids=sorted({x['id'] for x in r})
        if not ids: continue
        for a,b,why in [('full','removed','Cost of removing old KV'),('evidence','removed','Gain from the right chunks'),
                        ('evidence','random','Right chunks vs random chunks'),('removed','recent_text','What the running summary remembers'),
                        ('full','evidence','Gap left after recall'),('full','recent_text','Value of the old text')]:
            d=[ix[i,a]-ix[i,b] for i in ids]; rng=random.Random(0)
            boot=sorted(mean(rng.choices(d,k=len(d))) for _ in range(4000))
            out.append(dict(task=task,comparison=f'{a} - {b}',meaning=why,n=len(d),points=round(mean(d),2),
                low95=round(boot[100],2),high95=round(boot[3899],2),wins=sum(x>0 for x in d),losses=sum(x<0 for x in d)))
    return out

def verdict(rows):
    """Rule fixed before the run."""
    c={(x['task'],x['comparison']):x for x in compare(rows)}; res={}
    for task in ('synthetic','locomo'):
        if (task,'full - removed') not in c: continue
        old,cost,gain=(c[task,k] for k in ('full - recent_text','full - removed','evidence - removed'))
        if old['points']<20 or old['low95']<10: res[task]='TEST NOT USABLE: full history barely helps'
        elif cost['points']<10 or cost['low95']<=0: res[task]='LITTLE TO RECALL: removing old KV costs too little'
        elif gain['points']>=cost['points']/2 and gain['low95']>0: res[task]='RECALL HELPS: continue to label tests'
        else: res[task]='RECALL TOO WEAK: right chunks do not repair the loss'
    return res

def save(rows):
    for name,data in [('answers',rows),('summary',summarize(rows)),('comparisons',compare(rows))]:
        if data:
            with (root/f'{name}.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    (root/'rows.json').write_text(json.dumps(rows,ensure_ascii=False))
    (root/'environment.json').write_text(json.dumps(dict(model='Qwen/Qwen3.5-4B',revision=REVISION,torch=torch.__version__,
        transformers=transformers.__version__,dtype=str(model.dtype),chunk=C,recent=W,k=K,responses=len(rows))))
    shutil.make_archive(str(root),'zip',root)
