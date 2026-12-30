SAMPLE=dict(old=5,never=2,trick=5,recent=3)      # questions per moment
CHECK=('Question: {}\nProposed answer: {}\nDoes the conversation above clearly state this answer, for the same person and the same event '
       'as in the question? Reply yes or no.')
first_ids=lambda *w:[encode(x)[0] for x in w]
UNKNOWN,YES,NO=first_ids('unknown','Unknown'),first_ids('yes','Yes'),first_ids('no','No')
refused=lambda text:bool(REFUSE.search(text.lower())) or not text.strip()

def reply(cache,prompt,pos):
    """Greedy answer with its time and how strongly the first word leans to 'unknown'."""
    began=tick(); ids=torch.tensor([prompt],device=device); out=[]; lean=None
    for _ in range(CAP):
        logits=forward(ids,cache,pos)
        if not torch.isfinite(logits).all(): raise FloatingPointError('Nonfinite logits')
        if lean is None: lean=logits[0].float().log_softmax(-1)[UNKNOWN].logsumexp(0).item()
        pos+=ids.size(1); ids=logits.argmax(-1,keepdim=True)
        if ids.item() in tok.all_special_ids: break
        out.append(ids.item())
    text=tok.decode(out).strip()
    return dict(answer=text,unknown_lean=lean,ms=1000*(tick()-began))

def supported(cache,question,text,pos):
    """Ask the model whether what it can see really states the answer. Positive leans to yes."""
    began=tick(); lp=forward(torch.tensor([encode(CHECK.format(question,text)+suffix)],device=device),cache,pos)[0].float().log_softmax(-1)
    return dict(check=(lp[YES].logsumexp(0)-lp[NO].logsumexp(0)).item(),check_ms=1000*(tick()-began))

def run6(chats_,on_save=lambda rows:None):
    rows,began=[],time.time()
    for chat in chats_:
        ids,ms=moments(chat); live,pos=DynamicCache(config=text_config),0
        for x in ms:
            for part in torch.tensor([ids[pos:x['n']]],device=device).split(1024,1): forward(part,live,pos); pos+=part.size(1)
            n,m,s=x['n'],x['m'],x['s']; store=Offloaded(live,s,m,n)
            texts=tok.batch_decode([ids[s+j*C:s+(j+1)*C] for j in range(m)])
            for g,q in x['qs']:
                prompt=encode(PROMPTS['short'].format(q['question'])+suffix); r={}
                r['none']=reply(store.base(),prompt,n)                                   # before any recall
                t=time.perf_counter(); found=bm25(texts,q['question']); search_ms=1000*(time.perf_counter()-t)
                back,gather,copy_ms=store.recall(store.base(),sorted(found)); r['kv']=reply(view(back),prompt,n); r['kv']['ms']+=gather+copy_ms+search_ms
                t=tick(); text_ids=ids[:s]+pasted(sorted(found),ids,s)+encode(RECENT)+ids[s+m*C:n]; rag=DynamicCache(config=text_config)
                forward(torch.tensor([text_ids],device=device),rag,0); read_ms=1000*(tick()-t)
                r['rag']=reply(view(rag),prompt,len(text_ids)); r['rag']['ms']+=read_ms+search_ms
                r['full']=reply(view(live),prompt,n)
                for k,cache,at in (('kv',back,n),('rag',rag,len(text_ids))):
                    r[k].update(dict(check=None,check_ms=0.) if refused(r[k]['answer']) else supported(cache,q['question'],r[k]['answer'],at))
                known=g in ('old','recent'); gold=q['gold'] if known else 'unknown'
                for v in r.values(): v['score']=score(v['answer'],gold,q['category'] if known else 5)
                rows.append(dict(chat=chat['id'],n=n,group=g,id=q['id'],category=NAMES[q['category']],question=q['question'],gold=gold,chunks=found,
                    **{f'{k}_{a}':b for k,v in r.items() for a,b in v.items()}))
            del store
        del live; gc.collect(); on_save(rows)
        print(chat['id'],'questions',len(rows),'minutes',round((time.time()-began)/60,1),flush=True)
    return rows

def apply(rows,source,trigger,signal=None,limit=None):
    """Outcome of a policy: (score, recalled, answer time). `limit` maps each chat to the lowest accepted signal."""
    out=[]
    for r in rows:
        if source in ('none','full'): out.append((r[source+'_score'],0,r[source+'_ms'])); continue
        wait=0.
        if trigger:                                       # step 1: the model answers without old KV first
            wait=r['none_ms']
            if not refused(r['none_answer']): out.append((r['none_score'],0,wait)); continue
        point,ms=r[source+'_score'],wait+r[source+'_ms']
        if signal:                                        # step 2: reject answers that the recalled part does not support
            v=r[source+'_check'] if signal=='check' else -r[source+'_unknown_lean']
            if signal=='check': ms+=r[source+'_check_ms']
            if not refused(r[source+'_answer']) and v<limit[r['chat']]: point=float(r['group'] in ('never','trick'))
        out.append((point,1,ms))
    return out

GROUPS=['old','recent','never','trick']
def by_group(rows,out,i=0): return {g:mean(o[i] for r,o in zip(rows,out) if r['group']==g) for g in GROUPS}

def limits(rows,source,signal):
    """Each chat gets the limit that is best on the OTHER chats: highest mean of the old and trick scores."""
    res={}
    for c in sorted({r['chat'] for r in rows}):
        other=[r for r in rows if r['chat']!=c]
        v=sorted((r[source+'_check'] if signal=='check' else -r[source+'_unknown_lean']) for r in other if not refused(r[source+'_answer']))
        options=[-1e9]+[v[int(len(v)*k/40)] for k in range(40)] if v else [-1e9]; best=None
        for o in options:
            g=by_group(other,apply(other,source,True,signal,dict.fromkeys({r['chat'] for r in other},o))); value=(g['old']+g['trick'])/2
            if best is None or value>best[0]+1e-9: best=(value,o)
        res[c]=best[1]
    return res

def policies(rows):
    p={'never recall':('none',False),'always recall':('kv',False),'step 1 only':('kv',True),
       'two steps':('kv',True,'check'),'two steps, confidence':('kv',True,'lean'),
       'RAG always':('rag',False),'RAG two steps':('rag',True,'check'),'full chat':('full',False)}
    out={k:apply(rows,*v[:2],*((v[2],limits(rows,v[0],v[2])) if len(v)>2 else ())) for k,v in p.items()}
    out['perfect trigger']=[(r['kv_score'],1,r['kv_ms']) if r['group']=='old' else (r['none_score'],0,r['none_ms']) if r['group']=='recent' else (1.,0,0.) for r in rows]
    return out

def table6(rows,pol):
    out=[]
    for k,o in pol.items():
        a,b=by_group(rows,o),by_group(rows,o,1); knows=[x[2] for r,x in zip(rows,o) if r['group']=='old']
        out.append(dict(policy=k,**{g:round(100*a[g],1) for g in GROUPS},average=round(100*mean(a.values()),1),
            recalled_old_pct=round(100*b['old'],1),recalled_recent_pct=round(100*b['recent'],1),answer_ms_old=None if k=='perfect trigger' else round(median(knows))))
    return out

def compare6(rows,pol,reps=4000):
    """Paired 95% intervals. Resamples moments inside each chat."""
    keys=sorted({(r['chat'],r['n']) for r in rows}); at={k:i for i,k in enumerate(keys)}; chat={}
    for i,k in enumerate(keys): chat.setdefault(k[0],[]).append(i)
    rng=np.random.default_rng(0); pick=np.concatenate([rng.choice(v,(reps,len(v))) for v in chat.values()],1); out=[]
    for a,b in [('two steps','always recall'),('step 1 only','always recall'),('two steps','step 1 only'),('two steps','two steps, confidence'),
                ('two steps','RAG always'),('two steps','RAG two steps'),('two steps','full chat')]:
        boots=[]
        for g in GROUPS+['average']:
            if g!='average':
                t=np.zeros((len(keys),2))
                for r,x,y in zip(rows,pol[a],pol[b]):
                    if r['group']==g: t[at[r['chat'],r['n']]]+=(100*(x[0]-y[0]),1)
                z=t[pick].sum(1); d=z[:,0]/np.maximum(z[:,1],1); boots.append(d); point=t[:,0].sum()/t[:,1].sum()
            else: d=np.mean(boots,0); point=mean(x['points'] for x in out[-4:])
            out.append(dict(policy=a,against=b,on=g,points=round(float(point),1),low=round(float(np.quantile(d,.025)),1),high=round(float(np.quantile(d,.975)),1)))
    return out

def verdict6(table,compared):
    """Rule fixed before the run. Compares the two-step trigger with recalling every time."""
    t={r['policy']:r for r in table}; c={r['on']:r for r in compared if r['policy']=='two steps' and r['against']=='always recall'}
    better=c['trick']['low']>0; safe=c['old']['points']>=-3 and c['recent']['points']>=-3
    if better and c['trick']['points']>=15 and safe and t['two steps']['recalled_recent_pct']<=20: d='TWO-STEP TRIGGER WORKS'
    elif better and c['average']['low']>0: d='TRADE-OFF: better at saying unknown, but it costs correct answers or is a small gain'
    else: d='TRIGGER DOES NOT HELP'
    return dict(against_always_recall={k:v['points'] for k,v in c.items()},recalled_recent_pct=t['two steps']['recalled_recent_pct'],decision=d)

def save6(rows,extra=None):
    (root/'rows.json').write_text(json.dumps(rows,ensure_ascii=False))
    for name,data in (extra or {}).items():
        with (root/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    (root/'environment.json').write_text(json.dumps(dict(model='Qwen/Qwen3.5-4B',revision=REVISION,torch=torch.__version__,transformers=transformers.__version__,
        chunk=C,recent=W,k=K,questions=len(rows))))
    shutil.make_archive(str(root),'zip',root)
