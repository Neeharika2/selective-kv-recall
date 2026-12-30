import bisect,math
import numpy as np
CUTS,SAMPLE=12,dict(old=8,never=8,trick=6,recent=99)      # moments per chat, questions per moment
GROUPS=['old','recent','never','trick']                     # only 'old' needs recall

def moments(chat):
    """Pick moments (after a finished message) that catch many questions about recent text, spread over 15-90% of the chat."""
    enc=tok(chat['history'],add_special_tokens=False,return_offsets_mapping=True); ids,off=enc['input_ids'],enc['offset_mapping']
    ends=[b for _,b in off]; end=chat['history'].index('<|im_start|>user\n')+len('<|im_start|>user\n')
    s=next(i for i,(a,_) in enumerate(off) if a>=end); options=[]
    for e in chat['ends']:
        n=bisect.bisect_right(ends,e); m=(n-s-W)//C
        if not .15*len(ids)<=n<=.9*len(ids): continue
        edge=off[s+m*C][0]; seen=off[n-1][1]; group={}
        for q in chat['qs']:
            where='old' if q['last']<=edge else 'recent' if q['first']>=edge and q['last']<=seen else 'never' if q['first']>=seen else None
            if q['category']==5: where='trick' if where=='old' else None      # the tempting text is in the old part
            if where: group.setdefault(where,[]).append(q)
        options.append((n,m,group))
    lo,hi=.15*len(ids),.9*len(ids); step=(hi-lo)/CUTS; picked=[]
    for i in range(CUTS):                                    # best moment inside each equal slice of the chat
        inside=[o for o in options if lo+i*step<=o[0]<lo+(i+1)*step]
        if inside: picked.append(max(inside,key=lambda o:(len(o[2].get('recent',[])),o[0])))
    out=[]
    for n,m,group in picked:
        rng=random.Random(f"{chat['id']}-{n}")
        qs=[(g,q) for g in GROUPS for q in (rng.sample(group.get(g,[]),min(SAMPLE[g],len(group.get(g,[])))))]
        out.append(dict(n=n,m=m,s=s,qs=qs))
    return ids,out

def search_features(texts,m,question):
    """Word-match signals: best old chunk, its share of the question's word weight, gap to the next, and the same for recent text."""
    w=lambda t:re.findall('[a-z0-9]+',t.casefold()); docs=[Counter(w(t)) for t in texts]; N=len(docs)
    df=Counter(x for d in docs for x in d); avg=sum(sum(d.values()) for d in docs)/N; words_=sorted(set(w(question)))
    idf={x:math.log1p((N-df[x]+.5)/(df[x]+.5)) for x in words_}; total=sum(idf.values())
    sc=[sum(idf[x]*d[x]*2.2/(d[x]+1.2*(.25+.75*sum(d.values())/avg)) for x in words_) for d in docs]
    old=sorted(sc[:m],reverse=True)+[0.]; recent=max(sc[m:])
    cover=lambda ds:max(sum(idf[x] for x in words_ if d[x]) for d in ds)/total
    unseen=sum(idf[x] for x in words_ if not df[x])/total
    return [old[0],old[0]/total,old[0]-old[1],cover(docs[:m]),recent,recent/total,cover(docs[m:]),unseen]

def ridge(X,y,w,Z,lams):
    """Weighted ridge. Returns one score column per strength. Works on the smaller side of the matrix, so it is fast."""
    X,Z,y,w=(torch.as_tensor(v,dtype=torch.float64,device=device) for v in (X,Z,y,w))
    mu=(w[:,None]*X).sum(0)/w.sum(); sd=((w[:,None]*(X-mu)**2).sum(0)/w.sum()).sqrt()+1e-6
    d=X.size(1)**.5; X=(X-mu)/sd/d; Z=(Z-mu)/sd/d; r=w.sqrt()[:,None]; A=X*r; t=r[:,0]*(y-(w*y).sum()/w.sum())
    small=A.size(1)<A.size(0); e,U=torch.linalg.eigh(A.T@A if small else A@A.T); e=e.clamp(min=0)
    b,left=(U.T@(A.T@t),Z@U) if small else (U.T@t,(Z@A.T)@U)
    return torch.stack([left@(b/(e+l)) for l in lams],1).cpu().numpy()

def pair_auc(score,rows,other):
    """Chance that an 'old' question outranks an `other` question asked at the SAME moment, so chat length cannot help."""
    by={}
    for x,r in zip(score,rows): by.setdefault((r['chat'],r['n']),{}).setdefault(r['group'],[]).append(x)
    out={}
    for k,g in by.items():
        a,b=np.array(g.get('old',[])),np.array(g.get(other,[]))
        if len(a) and len(b): d=a[:,None]-b[None]; out[k]=(float((d>0).sum()+.5*(d==0).sum()),d.size)
    return out

def auc3(score,rows,pick=None):
    res=[]
    for g in GROUPS[1:]:
        t=pair_auc(score,rows,g); keys=pick if pick is not None else t
        v=[t[k] for k in keys if k in t]; res.append(sum(a for a,_ in v)/max(1,sum(b for _,b in v)))
    return res

LAMS=[.003,.03,.3,3.,30.]
def crossfit(X,rows):
    """Each chat is scored by a rule learned only on the other chats. Strength is also chosen without it."""
    X=np.asarray(X,dtype=np.float64); chat=np.array([r['chat'] for r in rows]); y=np.array([r['group']=='old' for r in rows],float)
    size=Counter(r['group'] for r in rows); w=np.array([(3. if r['group']=='old' else 1.)/size[r['group']] for r in rows]); w/=w.mean()
    out=np.zeros(len(rows))
    for c in sorted(set(chat)):
        tr=np.where(chat!=c)[0]; te=np.where(chat==c)[0]; inner=np.zeros((len(tr),len(LAMS)))
        for d in sorted(set(chat[tr])):
            a=chat[tr]!=d; inner[~a]=ridge(X[tr][a],y[tr][a],w[tr][a],X[tr][~a],LAMS)
        rr=[rows[i] for i in tr]; best=int(np.argmax([mean(auc3(inner[:,j],rr)) for j in range(len(LAMS))]))
        z=ridge(X[tr],y[tr],w[tr],X[te],LAMS)[:,best]; out[te]=z
    return out

UNKNOWN=[encode(x)[0] for x in ('unknown','Unknown')]
def fork(cache,states=None):
    """Copy of a cache. With `states`, the running summary comes from another chat and everything else stays."""
    new=view(cache)
    if states is not None:
        for i in LIN: new.layers[i].recurrent_states[0]=states.layers[i].recurrent_states[0].clone()
    return new

caught={}; blocks=model.model.layers; READ=[len(blocks)//2-1,3*len(blocks)//4-1,len(blocks)-1]
def catch(name):
    def hook(_,__,out): caught[name]=(out[0] if isinstance(out,tuple) else out)[0].detach()
    return hook
for i in LIN: blocks[i].linear_attn.register_forward_hook(catch(('lin',i)))
for i in READ: blocks[i].register_forward_hook(catch(('hid',i)))

def read(cache,prompt,pos,words_):
    """Read the question once, before any recall, and collect every signal."""
    before={i:cache.layers[i].recurrent_states[0].float().clone() for i in LIN} if cache.get_seq_length(ATT[0]) else None
    logits=forward(torch.tensor([prompt],device=device),cache,pos)[0].float()
    if not torch.isfinite(logits).all(): raise FloatingPointError('Nonfinite logits')
    lp=logits.log_softmax(-1); top=lp.topk(2).values; p=lp.exp()
    lin=sum(caught['lin',i].float() for i in LIN)                    # everything the running-summary layers returned
    drift=[] if before is None else [((cache.layers[i].recurrent_states[0].float()-before[i]).norm()/(before[i].norm()+1e-6)).item() for i in LIN]
    f=lambda x:x.cpu().numpy().astype(np.float32)
    return dict(summary=f(torch.cat([lin[-1],lin[words_[0]:words_[1]].mean(0)])),hidden=f(torch.cat([caught['hid',i][-1].float() for i in READ])),
        drift=np.array(drift,np.float32),confidence=np.array([-(p*lp).sum().item(),top[0].item(),(top[0]-top[1]).item(),lp[UNKNOWN].logsumexp(0).item()],np.float32),
        guess=int(logits.argmax()))

def ask(question):
    a,b=PROMPTS['short'].split('{}'); x=encode(a.rstrip(' ')); y=encode(' '+question); z=encode(b+suffix)
    return x+y+z,(len(x),len(x)+len(y))

def run5(chats_):
    """Pass 1 reads each chat once and stores small snapshots. Pass 2 asks the questions with old KV already gone."""
    began=time.time(); snaps=[]
    for chat in chats_:
        ids,ms=moments(chat); cache,pos=DynamicCache(config=text_config),0; row=[]
        for x in ms:
            for part in torch.tensor([ids[pos:x['n']]],device=device).split(1024,1): forward(part,cache,pos); pos+=part.size(1)
            row.append(dict(x,kept=view(cache,positions([],x['s'],x['m'],x['n']))))
        snaps.append((chat,ids,row)); del cache; gc.collect()
        print(chat['id'],'read',len(ids),'tokens, moments',len(row),'minutes',round((time.time()-began)/60,1),flush=True)
    rows,sig,alone=[],{k:[] for k in ('own','swapped','recent','question')},{}
    for c,(chat,ids,row) in enumerate(snaps):
        donor=snaps[(c+1)%len(snaps)][2]; head=ids[:row[0]['s']]
        for j,x in enumerate(row):
            n,m,s=x['n'],x['m'],x['s']; tail=ids[s+m*C:n]
            recent=DynamicCache(config=text_config); forward(torch.tensor([head],device=device),recent,0); forward(torch.tensor([tail],device=device),recent,s+m*C)
            texts=tok.batch_decode([ids[s+k*C:min(s+(k+1)*C,n)] for k in range(-(-(n-s)//C))])
            for g,q in x['qs']:
                prompt,at=ask(q['question'])
                sig['own'].append(read(fork(x['kept']),prompt,n,at))                                      # what the real system has
                sig['swapped'].append(read(fork(x['kept'],donor[j%len(donor)]['kept']),prompt,n,at))      # another chat's running summary
                sig['recent'].append(read(fork(recent),prompt,n,at))                                      # never saw the old text
                if q['id'] not in alone:
                    e=DynamicCache(config=text_config); forward(torch.tensor([head],device=device),e,0); alone[q['id']]=read(e,prompt,len(head),at)
                sig['question'].append(alone[q['id']])
                rows.append(dict(chat=chat['id'],n=n,group=g,id=q['id'],category=NAMES[q['category']],question=q['question'],
                    search=search_features(texts,m,q['question']),says_unknown=sig['own'][-1]['guess'] in UNKNOWN))
        print(chat['id'],'questions',len(rows),'minutes',round((time.time()-began)/60,1),flush=True)
    return rows,sig

def signals(rows,sig):
    """Held-out score for every signal. All use the same learning recipe."""
    X=lambda v,k:np.stack([r[k] for r in sig[v]]); search=np.array([r['search'] for r in rows])
    feats={'search':search,'confidence':X('own','confidence'),'summary':X('own','summary'),
        'summary, other chat':X('swapped','summary'),'summary, recent text only':X('recent','summary'),'question only':X('question','summary'),
        'summary change':X('own','drift'),'hidden state':X('own','hidden'),'hidden state, recent text only':X('recent','hidden'),
        'search and confidence':np.concatenate([search,X('own','confidence')],1)}
    out={k:crossfit(v,rows) for k,v in feats.items()}
    rank=lambda v:np.argsort(np.argsort(v))/len(v)
    out['search and summary']=rank(out['search'])+rank(out['summary'])
    return out

def table5(rows,scores):
    out=[]; group=np.array([r['group'] for r in rows])
    for k,v in scores.items():
        a=auc3(v,rows); cut=np.quantile(v[group=='old'],.1)      # keep 90% of the questions that need recall
        out.append(dict(signal=k,vs_recent=a[0],vs_never=a[1],vs_trick=a[2],average=mean(a),
            **{f'skipped_{g}_pct':100*float((v[group==g]<cut).mean()) for g in GROUPS}))
    return [{k:round(v,3) if isinstance(v,float) else v for k,v in r.items()} for r in out]

RIVALS=['search','confidence','summary, recent text only','question only']
def compare5(rows,scores,reps=2000):
    """Paired intervals. Resamples moments inside each chat."""
    keys=sorted({(r['chat'],r['n']) for r in rows}); chat={}; [chat.setdefault(k[0],[]).append(i) for i,k in enumerate(keys)]
    rng=np.random.default_rng(0); picks=np.concatenate([rng.choice(v,(reps,len(v))) for v in chat.values()],1)
    def boot(v):
        out=[]
        for g in GROUPS[1:]:
            t=pair_auc(v,rows,g); a=np.array([t.get(k,(0,0)) for k in keys],float); z=a[picks].sum(1); out.append(z[:,0]/np.maximum(z[:,1],1))
        return np.stack(out)
    want={'summary':RIVALS+['summary, other chat'],'search and summary':['search','search and confidence']}; done={k:boot(scores[k]) for k in {*want,*sum(want.values(),[])}}
    out=[]
    for a,bs in want.items():
        for b in bs:
            x,y=auc3(scores[a],rows),auc3(scores[b],rows)
            for name,i in [('average',slice(None)),('trick',slice(2,3))]:
                d=(done[a][i]-done[b][i]).mean(0)
                out.append(dict(signal=a,against=b,on=name,gain=round(mean(x[i])-mean(y[i]),3),low=round(float(np.quantile(d,.025)),3),high=round(float(np.quantile(d,.975)),3)))
    return out

def verdict5(table,compared):
    """Rule fixed before the run."""
    t={r['signal']:r for r in table}; c={(r['signal'],r['against'],r['on']):r for r in compared}
    wins=lambda on:all(c['summary',b,on]['low']>0 for b in RIVALS)
    if t['summary']['average']>=.75 and wins('average'): d='SUMMARY SIGNAL WORKS: build the trigger on the running summary'
    elif t['summary']['vs_trick']>=.60 and wins('trick'): d='SUMMARY HELPS ON TRICK QUESTIONS: build a trigger from search plus summary'
    elif max(t[k]['average'] for k in ('search','confidence','search and confidence'))>=.75: d='SUMMARY ADDS NOTHING CLEAR: only a simpler search/confidence trigger is supported'
    else: d='NO USEFUL SIGNAL'
    return dict(summary=t['summary'],search=t['search'],decision=d)

def save_signals(rows,sig):
    """Saved first, so a problem in the analysis cannot lose the run."""
    (root/'rows.json').write_text(json.dumps(rows,ensure_ascii=False))
    np.savez_compressed(root/'signals.npz',**{f'{v}_{k}':np.stack([r[k] for r in sig[v]]).astype(np.float16) for v in ('own','recent') for k in ('summary','confidence')},
        own_drift=np.stack([r['drift'] for r in sig['own']]))
    shutil.make_archive(str(root),'zip',root)

def save5(rows,scores,table,compared,decision):
    for name,data in [('summary',table),('comparisons',compared),('scores',[dict({k:v for k,v in r.items() if k!='search'},**{'score: '+k:float(v[i]) for k,v in scores.items()}) for i,r in enumerate(rows)])]:
        with (root/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    (root/'environment.json').write_text(json.dumps(dict(model='Qwen/Qwen3.5-4B',revision=REVISION,torch=torch.__version__,transformers=transformers.__version__,
        chunk=C,recent=W,moments_per_chat=CUTS,questions=len(rows),verdict=decision)))
    shutil.make_archive(str(root),'zip',root)
