import torch.nn.functional as F
from sklearn.cluster import KMeans
from transformers import AutoModel
import transformers.modeling_utils as mu
# EpiCache settings from the paper and its public code (apple/ml-epicache)
EPISODES,TURNS,SAMPLES,ALPHA,BLOCK,BIG=4,4,8,1.3,2048,4096
GUIDE=('\n\nExtract essential information from this conversation segment. Identify speaker names, personas, key events with dates/times, personal details, '
       'commitments, opinions, relationships, emotional moments, and unique experiences.')
METHODS=['ours','ours_block','epi_block','epi_block_4k','epi_full','epi_full_4k']; COPIED=['full','now4','rag8_date']
H=text_config.num_key_value_heads; Q=text_config.num_attention_heads

# ---------- attention that allows a different set of kept tokens in every head and layer ----------
PIECE,PLAIN=256,1024
STATE=dict(valid=None,tape=None,mask=None)
plain_attention=mu.ALL_ATTENTION_FUNCTIONS['sdpa']
def flexible_attention(module,q,k,v,mask,**kw):
    n=q.size(2); past=k.size(2)-n
    if STATE['tape'] is not None: STATE['tape'][module.layer_idx]=importance(q[0],k[0,:,:past],STATE['valid'] and STATE['valid'][module.layer_idx],module.scaling)
    if STATE['mask'] is not None: mask=STATE['mask']
    elif STATE['valid'] is not None:
        ok=STATE['valid'][module.layer_idx]; ok=F.pad(ok,(0,past-ok.size(1)),value=True)            # tokens added after the kept part are all visible
        own=torch.ones(n,n,dtype=torch.bool,device=q.device).tril()
        mask=torch.cat([ok[:,None].expand(H,n,past),own[None].expand(H,n,n)],-1).repeat_interleave(Q//H,0)[None]
    special=any(x is not None for x in STATE.values())
    if n<=(PIECE if special else max(PIECE,PLAIN)): return plain_attention(module,q,k,v,mask,**kw)
    out=[]                                         # long inputs go in pieces, which gives the same result with far less memory
    for a in range(0,n,PIECE):
        z=min(a+PIECE,n)
        if mask is None: seen=torch.arange(past+n,device=q.device)[None]<=past+torch.arange(a,z,device=q.device)[:,None]; seen=seen[None,None]
        else: seen=mask[:,:,a:z]
        out.append(plain_attention(module,q[:,:,a:z],k,v,seen,**kw)[0])
    return torch.cat(out,1),None
mu.ALL_ATTENTION_FUNCTIONS['sdpa']=flexible_attention

def importance(q,k,ok,scale):
    """Highest attention that any prompt token gives each stored token, per head (as in the EpiCache code)."""
    best=torch.zeros(k.shape[:2],device=q.device); q=q.reshape(H,-1,q.size(-1))                       # heads that share keys are stacked
    for part in q.split(512,1):
        a=(part.float()@k.float().transpose(1,2))*scale
        if ok is not None: a=a.masked_fill(~ok[:,None],-torch.inf)
        best=torch.maximum(best,a.softmax(-1).amax(1))
    return best if ok is None else best.masked_fill(~ok,-1.)

def run(ids,cache,pos,valid=None,tape=False):
    STATE.update(valid=valid,tape={} if tape else None)
    try: forward(torch.tensor([ids],device=device),cache,pos); return STATE['tape']
    finally: STATE.update(valid=None,tape=None)

def keep_best(cache,valid,scores,budget):
    """In each layer keep the highest-scoring key-value pairs over all heads, then pack them."""
    new=DynamicCache(config=text_config); mask={}
    for a,i in enumerate(ATT):
        k,v,s=cache.layers[i].keys[0],cache.layers[i].values[0],scores[i]; ok=torch.ones_like(s,dtype=torch.bool) if valid is None else valid[i]
        n=min(int(budget[a])*H,int(ok.sum())); on=torch.zeros(s.numel(),dtype=torch.bool,device=s.device); on[s.flatten().topk(n).indices]=True; on=on.view_as(s)&ok
        L=int(on.sum(1).max()); order=on.int().argsort(dim=1,descending=True,stable=True)[:,:L]; mask[i]=on.gather(1,order)
        take=lambda x:x.gather(1,order[...,None].expand(-1,-1,x.size(-1)))[None]
        new.update(take(k).clone(),take(v).clone(),i)
    for i in LIN: new.layers[i]=copy.deepcopy(cache.layers[i])
    return new,mask

def moved(cache,where):
    """Copy a cache to CPU or GPU memory. Topic caches wait on the CPU, as in the paper."""
    new=DynamicCache(config=text_config)
    for i in ATT: new.update(cache.layers[i].keys.to(where),cache.layers[i].values.to(where),i)
    for i in LIN:
        new.layers[i]=copy.copy(cache.layers[i])
        for name in ('recurrent_states','conv_states'):
            x=getattr(cache.layers[i],name); setattr(new.layers[i],name,{k:v.to(where) for k,v in x.items()} if isinstance(x,dict) else [v.to(where) for v in x])
    return new

# ---------- EpiCache ----------
def layer_budgets(text):
    """Layers whose keys change most when reading in blocks get more room (paper section 3.2, code defaults)."""
    ids=encode(text)[:8192]; n=len(ids); t=torch.arange(n,device=device); block=t//4096
    seen=(block[:,None]==block[None])|(t[None]<128)|((block[:,None]==block[None]+1)&(t[None]%4096>=2048)); seen&=t[None]<=t[:,None]
    a=DynamicCache(config=text_config); forward(torch.tensor([ids],device=device),a,0); STATE['mask']=seen[None,None]
    b=DynamicCache(config=text_config)
    try: forward(torch.tensor([ids],device=device),b,0)
    finally: STATE['mask']=None
    alike=[]
    for i in ATT:
        x,y=(c.layers[i].keys[0].float() for c in (a,b))
        alike.append(mean(F.cosine_similarity(p.flatten(1),r.flatten(1),dim=1).mean().item() for p,r in zip(x.split(100,1),y.split(100,1))))
    s=np.array(alike); w=(1-(s-s.min())/(s.max()-s.min()))**ALPHA; w=np.maximum(w/w.sum()*len(w),.25)
    return w/w.mean(),alike                       # scaled so that the total is exactly the allowed memory

def topics(item,embed):
    """Group the chat into 4 topics. Each has a centre and a guide prompt of its 8 most typical segments."""
    seg=[''.join(f'{a} said, "{b}"\n' for a,b in item['turns'][i:i+TURNS]) for i in range(0,len(item['turns']),TURNS)]
    v=embed([f'Task: Analyze conversation content to identify main topics and themes\nQuery: What are the main topics and themes discussed in this conversation?\n\nDocument: {x}' for x in seg])
    km=KMeans(n_clusters=EPISODES,random_state=42,n_init=10).fit(v); out=[]
    for c in range(EPISODES):
        mine=np.where(km.labels_==c)[0]; near=v[mine]@km.cluster_centers_[c]; top=sorted(mine[np.argsort(-near)[:SAMPLES]])
        out.append(encode(GUIDE)+encode(suffix)+encode(''.join(seg[i]+'\n' for i in top)))
    return km.cluster_centers_,out

def epi_read(ids,guide,budget):
    """Read block by block. After each block keep only the budget, scored by the topic's guide prompt."""
    cache,valid,pos=DynamicCache(config=text_config),None,0
    for at in range(0,len(ids),BLOCK):
        part=ids[at:at+BLOCK]; run(part,cache,pos,valid); pos+=len(part)
        if valid is not None: valid={i:F.pad(m,(0,len(part)),value=True) for i,m in valid.items()}
        cache,valid=keep_best(cache,valid,run(guide,view(cache),pos,valid,tape=True),budget)
    return cache,valid

# ---------- ours ----------
def our_read(ids,s,budget):
    """Read in the same blocks with the same GPU budget: the system message and the newest tokens stay, everything else is stored away."""
    cache,pos,store=DynamicCache(config=text_config),0,{i:[[],[]] for i in ATT}
    for at in range(0,len(ids),BLOCK):
        part=ids[at:at+BLOCK]; run(part,cache,pos); pos+=len(part)
        for i in ATT:
            l=cache.layers[i]
            for b,name in enumerate(('keys','values')):
                x=getattr(l,name); store[i][b].append(x[:,:,-len(part):].clone())
                if x.size(2)>budget: setattr(l,name,torch.cat([x[:,:,:s],x[:,:,-(budget-s):]],2))
    whole=DynamicCache(config=text_config)
    for i in ATT: whole.update(torch.cat(store[i][0],2),torch.cat(store[i][1],2),i)
    for i in LIN: whole.layers[i]=cache.layers[i]
    return whole

def solve(cache,valid,prompt,pos):
    STATE['valid']=valid
    try: return reply(view(cache),prompt,pos)
    finally: STATE['valid']=None

def run8(items,earlier,embed,weights,on_save=lambda *a:None):
    rows,info,began=[],[],time.time()
    for item in items:
        h=item['history']; ids,off,s,m=layout(h); n=len(ids); when=chunk_dates(item['dates'],off,s,m,h); search=better_index(h,off,s,m,when)
        dates=[(a,[i for i in range(s,s+m*C) if off[i][0]<b and off[i][1]>a]) for a,b in item['dates']]
        def visible(q):
            ch=search(q['question'],16); keep=set(positions(ch,s,m,n).tolist())
            for j in ch: keep|=set(([t for a,t in dates if a<=off[s+j*C][0]] or [[]])[-1])
            return torch.tensor(sorted(keep),device=device)
        keeps={q['id']:visible(q) for q in item['qs']}; M=round(mean(len(k) for k in keeps.values()))      # EpiCache gets our average size
        clock={}
        def timed(name,f): t=tick(); r=f(); clock[name]=round(tick()-t,1); return r
        full=timed('read_all',lambda:prefill(ids)); ours=timed('ours_block',lambda:our_read(ids,s,M))
        centres,guides=timed('topics',lambda:topics(item,embed)); epi={}
        scores=timed('epi_full',lambda:[run(g,view(full),n,tape=True) for g in guides])
        for name,size in (('',M),('_4k',BIG)):
            gc.collect(); b=np.maximum(1,np.floor(weights*size)).astype(int)
            park=lambda x:(moved(x[0],'cpu'),x[1]); epi['epi_full'+name]=[park(keep_best(full,None,x,b)) for x in scores]
            epi['epi_block'+name]=timed('epi_block'+name,lambda:[park(epi_read(ids,g,b)) for g in guides])
        def mib(c,valid): return 2*text_config.head_dim*2/2**20*(sum(int(x.sum()) for x in valid.values()) if valid else sum(H*c.layers[i].keys.size(2) for i in ATT))
        ask_v=embed(['\nQuery:'+q['question'] for q in item['qs']])
        for number,q in enumerate(item['qs']):
            prompt=encode(PROMPTS['short'].format(q['question'])+suffix); ev=evidence_chunks(q['spans'],off,s,m); topic=int(np.argmax(centres@ask_v[number]))
            base=dict(part=item['part'],chat=item['id'],id=q['id'],category=NAMES[q['category']],question=q['question'],gold=q['gold'],old_evidence=bool(ev),topic=topic)
            for c in COPIED: rows.append(dict(base,condition=c,**earlier[q['id']][c]))
            for c in METHODS:
                cache,valid=(view(full if c=='ours' else ours,keeps[q['id']]),None) if c.startswith('ours') else epi[c][topic]
                size=mib(cache,valid); cache=cache if valid is None else moved(cache,device); r=solve(cache,valid,prompt,n); rows.append(dict(base,condition=c,answer=r['answer'],score=score(r['answer'],q['gold'],q['category']),ms=r['ms'],visible_kv_mib=size))
        info.append(dict(chat=item['id'],tokens=n,our_tokens=M,**clock)); del full,ours,epi,scores,cache,valid; gc.collect(); on_save(rows,info)
        print(item['id'],'answers',len(rows),'our size',M,'tokens, minutes',round((time.time()-began)/60,1),flush=True)
    return rows,info

known=lambda rows,part:[r for r in rows if r['part'] in part and r['old_evidence'] and r['category']!='adversarial']
PARTS={'all':('new','earlier'),'new chats':('new',),'earlier chats':('earlier',)}
def table8(rows):
    out=[]
    for name,part in PARTS.items():
        for c in COPIED+METHODS:
            r=[x for x in known(rows,part) if x['condition']==c]; t=[x['score'] for x in rows if x['part'] in part and x['condition']==c and x['category']=='adversarial']
            if not r: continue
            by=lambda k:round(100*mean([x['score'] for x in r if x['category']==k] or [0]),1); size=[x['visible_kv_mib'] for x in r if x['visible_kv_mib'] is not None]
            out.append(dict(chats=name,condition=c,n=len(r),score=round(100*mean(x['score'] for x in r),1),single=by('single-hop'),multi=by('multi-hop'),dates=by('temporal'),
                trick_refused=round(100*mean(t),1) if t else None,visible_kv_mib=round(mean(size),1) if size else None,answer_ms=round(median(x['ms'] for x in r))))
    return out

PAIRS=[('ours','epi_full'),('ours_block','epi_block'),('ours','epi_block'),('ours','epi_full_4k'),('ours_block','epi_block_4k'),('ours','ours_block'),('full','ours'),('full','ours_block'),('epi_full','epi_block'),('ours_block','rag8_date')]
def compare8(rows,reps=4000):
    out=[]
    for name,part in PARTS.items():
        ix={(x['id'],x['condition']):100*x['score'] for x in known(rows,part)}; ids=sorted({i for i,_ in ix})
        if not ids: continue
        pick=np.random.default_rng(0).integers(0,len(ids),(reps,len(ids)))
        for a,b in PAIRS:
            d=np.array([ix[i,a]-ix[i,b] for i in ids]); z=d[pick].mean(1)
            out.append(dict(chats=name,comparison=f'{a} - {b}',n=len(ids),points=round(float(d.mean()),1),low=round(float(np.quantile(z,.025)),1),high=round(float(np.quantile(z,.975)),1),wins=int((d>0).sum()),losses=int((d<0).sum())))
    return out

def verdict8(compared):
    """Rule fixed before the run. Same visible memory, all 277 answerable questions."""
    c={r['comparison']:r for r in compared if r['chats']=='all'}; a,b=c['ours - epi_full'],c['ours_block - epi_block']; big=[c['ours - epi_full_4k'],c['ours_block - epi_block_4k']]
    d=('OURS IS BETTER THAN EPICACHE AT THE SAME MEMORY' if a['low']>0 and b['low']>0 else 'MIXED: ours is better in only one of the two reading modes' if a['low']>0 or b['low']>0
       else 'EPICACHE IS BETTER AT THE SAME MEMORY' if a['high']<0 and b['high']<0 else 'NO CLEAR DIFFERENCE')
    return dict(whole_chat_reading=a['points'],block_reading=b['points'],against_epicache_with_4k=[x['points'] for x in big],also_beats_4k=all(x['low']>0 for x in big),decision=d)

def same_as_test7(rows,earlier):
    r=[x for x in rows if x['condition']=='ours']; return f"{sum(x['answer']==earlier[x['id']]['new16_date']['answer'] for x in r)} of {len(r)}"

def save8(rows,info,extra=None):
    (root/'rows.json').write_text(json.dumps(rows,ensure_ascii=False))
    for name,data in dict(extra or {},times=info).items():
        with (root/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    (root/'environment.json').write_text(json.dumps(dict(model='Qwen/Qwen3.5-4B',revision=REVISION,torch=torch.__version__,transformers=transformers.__version__,chunk=C,recent=W,
        episodes=EPISODES,block=BLOCK,alpha=ALPHA,layer_weights=[round(float(x),3) for x in WEIGHTS],answers=len(rows))))
    shutil.make_archive(str(root),'zip',root)
