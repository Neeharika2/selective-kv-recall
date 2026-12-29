import gc
# Fixed before the run. Every method in a pair gets exactly the same chunks.
METHODS=['kv','rag_new','rag_chat']
PICKS=['search','correct']
COPIED=['full','removed','kv_search','kv_correct']     # answers from Test 3. The kv ones are also run again
INTRO='Excerpts from earlier in the conversation:\n'; GAP='\n[...]\n'; RECENT='\n\nMost recent part of the conversation:\n'
gpu=str(device).startswith('cuda')

def tick():
    if gpu: torch.cuda.synchronize()
    return time.perf_counter()
def used(): return torch.cuda.memory_allocated()/2**20 if gpu else 0.0
def peak(): return torch.cuda.max_memory_allocated()/2**20 if gpu else 0.0

class Offloaded:
    """Old attention KV lives in CPU memory. The GPU keeps the system message, recent KV and running summary."""
    def __init__(self,full,s,m,n):
        self.s,self.m,self.n=s,m,n
        k=full.layers[ATT[0]].keys; h,d=k.size(1),k.size(3)
        self.host=torch.empty((m,len(ATT),2,h,C,d),dtype=k.dtype,pin_memory=gpu)
        self.stage=torch.empty((16,len(ATT),2,h,C,d),dtype=k.dtype,pin_memory=gpu)
        for a,i in enumerate(ATT):
            for b,x in enumerate((full.layers[i].keys,full.layers[i].values)):
                self.host[:,a,b].copy_(x[0,:,s:s+m*C].unflatten(1,(m,C)).transpose(0,1))
        self.kept=view(full,positions([],s,m,n))
    def base(self): return view(self.kept)
    def recall(self,cache,chunks):
        """Copy the chosen chunks to the GPU and put them back in their original order."""
        t=tick(); size=len(chunks)
        torch.index_select(self.host,0,torch.tensor(chunks),out=self.stage[:size]); gather=time.perf_counter()-t
        t=tick(); x=self.stage[:size].to(device,non_blocking=True); copy_s=tick()-t
        for a,i in enumerate(ATT):
            layer=cache.layers[i]
            for b,name in enumerate(('keys','values')):
                old=getattr(layer,name); new=x[:,a,b].transpose(0,1).flatten(1,2)[None]
                setattr(layer,name,torch.cat([old[:,:,:self.s],new,old[:,:,self.s:]],2))
        return cache,1000*gather,1000*copy_s

def pasted(chunks,ids,s): 
    out=encode(INTRO)
    for a,j in enumerate(chunks): out+=(encode(GAP) if a else [])+ids[s+j*C:s+(j+1)*C]
    return out

def answer(cache,ids,pos,cap,began):
    """Greedy answer. First-token time counts from `began`."""
    read=len(ids); ids=torch.tensor([ids],device=device); out=[]; first=None; stop='limit'
    for _ in range(cap):
        logits=forward(ids,cache,pos)
        if not torch.isfinite(logits).all(): raise FloatingPointError('Nonfinite logits')
        pos+=ids.size(1); ids=logits.argmax(-1,keepdim=True); token=ids.item()
        if first is None: first=1000*(tick()-began)
        if token in tok.all_special_ids: stop='end'; break
        out.append(token)
    return dict(answer=tok.decode(out).strip(),stop=stop,tokens=len(out),read_tokens=read,first_token_ms=first,total_ms=1000*(tick()-began))

def one(method,store,ids,s,m,n,chunks,prompt,cap):
    start=used(); gather=copy_ms=0.0
    fresh=method=='rag_new'
    cache=DynamicCache(config=text_config) if fresh else store.base()    # copying the reusable state is not timed
    if gpu: torch.cuda.reset_peak_memory_stats()
    began=tick()
    if method=='kv':
        cache,gather,copy_ms=store.recall(cache,chunks); r=answer(cache,prompt,n,cap,began)
    elif fresh:                                   # ordinary RAG: read system message, excerpts, recent text, question
        r=answer(cache,ids[:s]+pasted(chunks,ids,s)+encode(RECENT)+ids[s+m*C:]+prompt,0,cap,began)
    else:                                         # paste excerpts into the running chat, just before the question
        r=answer(cache,encode('\n')+pasted(chunks,ids,s)+encode('\n\n')+prompt,n,cap,began)
    kv=sum(cache.layers[i].keys.nbytes+cache.layers[i].values.nbytes for i in ATT)/2**20
    return dict(r,gather_ms=gather,copy_ms=copy_ms,cache_kv_mib=kv,peak_extra_mib=peak()-start)

def run4(items,earlier,on_save=lambda *a:None):
    rows,memory,began=[],[],time.time()
    for number,item in enumerate(items):
        locomo=item['task']=='locomo'; cap=CAP if locomo else 32
        ids,off,s,m=layout(item['history']); n=len(ids)
        prompts={q['id']:encode((PROMPTS['short'].format(q['question']) if locomo else q['question'])+suffix) for q in item['qs']}
        gc.collect(); empty=used(); t=tick(); full=prefill(ids); prefill_s=tick()-t; with_full=used()-empty
        if number==0:      # warm up both code paths so the first timing is not special
            for _ in range(2): decode(view(full),prompts[item['qs'][0]['id']],n,4); prefill(ids[:700])
        full_time={}
        for q in item['qs'][:10]:
            c=view(full); t=tick(); full_time[q['id']]=answer(c,prompts[q['id']],n,cap,t); del c
        t=tick(); store=Offloaded(full,s,m,n); offload_s=tick()-t
        del full; gc.collect(); after=used()-empty
        memory.append(dict(task=item['task'],history=item['id'],history_tokens=n,cache_on_gpu_before_mib=round(with_full,2),
            cache_on_gpu_after_mib=round(after,2),kv_on_cpu_mib=round(store.host.nbytes/2**20,2),text_kib=round(len(item['history'].encode())/1024,1),
            read_history_s=round(prefill_s,2),offload_s=round(offload_s,3),weights_mib=round(empty,1)))
        texts=tok.batch_decode([ids[s+j*C:s+(j+1)*C] for j in range(m)])
        for number_q,q in enumerate(item['qs']):
            ev=evidence_chunks(q['spans'],off,s,m)
            t=time.perf_counter(); found=bm25(texts,q['question']); search_ms=1000*(time.perf_counter()-t)
            chosen=dict(search=found,correct=choose(q['id'],ev,m)[0])
            common=dict(task=item['task'],history=item['id'],id=q['id'],category=NAMES[q['category']] if locomo else q['category'],
                question=q['question'],gold=q['gold'],old_evidence=bool(ev))
            blank=dict.fromkeys(['stop','tokens','read_tokens','first_token_ms','total_ms','gather_ms','copy_ms','cache_kv_mib','peak_extra_mib','search_ms'])
            for c in ('full','removed'):
                o=earlier[q['id']][c]
                rows.append(dict(common,condition=c,answer=o['answer'],score=o['score'],chunks=None,**blank))
            if q['id'] in full_time:
                f=full_time[q['id']]
                rows.append(dict(common,condition='full_timed',score=grade(item['task'],q,f['answer']),chunks=None,**dict(blank,**f)))
            todo=[(a,b) for b in PICKS for a in METHODS]; k=(number+number_q)%len(todo)
            for method,pick in todo[k:]+todo[:k]:        # rotate the order so timing is fair
                r=one(method,store,ids,s,m,n,chosen[pick],prompts[q['id']],cap)
                rows.append(dict(common,condition=f'{method}_{pick}',score=grade(item['task'],q,r['answer']),chunks=chosen[pick],search_ms=search_ms,**r))
        del store
        on_save(rows,memory,earlier)
        if number<2 or number%10==9 or locomo: print(item['id'],'answers',len(rows),'minutes',round((time.time()-began)/60,1),flush=True)
    return rows,memory

ORDER=['full','removed']+[f'{a}_{b}' for b in PICKS for a in METHODS]
def summarize4(rows):
    out=[]
    for task in ('synthetic','locomo'):
        for c in ORDER+['full_timed']:
            r=[x for x in usable(rows,task) if x['condition']==c]
            if not r: continue
            mid=lambda f:round(median(x[f] for x in r),1) if r[0][f] is not None else None
            out.append(dict(task=task,condition=c,n=len(r),score=round(100*mean(x['score'] for x in r),2),read_tokens=mid('read_tokens'),
                first_token_ms=mid('first_token_ms'),total_ms=mid('total_ms'),copy_ms=mid('copy_ms'),search_ms=mid('search_ms'),
                cache_kv_mib=mid('cache_kv_mib'),peak_extra_mib=mid('peak_extra_mib')))
    return out

def compare4(rows):
    out=[]
    pairs=[('kv_search','rag_new_search'),('kv_search','rag_chat_search'),('kv_correct','rag_new_correct'),('kv_correct','rag_chat_correct'),
           ('rag_chat_search','rag_new_search'),('full','kv_search'),('full','rag_new_search')]
    for task in ('synthetic','locomo'):
        ix={(x['id'],x['condition']):100*x['score'] for x in usable(rows,task)}; ids=sorted({i for i,_ in ix})
        if not ids: continue
        for a,b in pairs:
            d=[ix[i,a]-ix[i,b] for i in ids]; rng=random.Random(0)
            boot=sorted(mean(rng.choices(d,k=len(d))) for _ in range(4000))
            out.append(dict(task=task,comparison=f'{a} - {b}',n=len(d),points=round(mean(d),2),low=round(boot[50],2),high=round(boot[3949],2),
                wins=sum(x>0 for x in d),losses=sum(x<0 for x in d)))
    return out

def verdict4(rows):
    """Rule fixed before the run. Compares both kinds of RAG on the chunks found by text search."""
    c={(x['task'],x['comparison']):x for x in compare4(rows)}; t={(x['task'],x['condition']):x for x in summarize4(rows)}
    rag=['rag_new_search','rag_chat_search']; real=[c['locomo',f'kv_search - {x}'] for x in rag]; made=[c['synthetic',f'kv_search - {x}'] for x in rag]
    speed=t['locomo','kv_search']['first_token_ms']/min(t['locomo',x]['first_token_ms'] for x in rag)
    better=all(x['low']>0 for x in real) and all(x['points']>=-5 for x in made)
    similar=all(x['points']>=-3 for x in real) and all(x['points']>=-5 for x in made)
    return dict(real_chat_points={x:y['points'] for x,y in zip(rag,real)},first_token_time_vs_fastest_rag=round(speed,2),
        decision='KV RECALL IS MORE ACCURATE' if better else 'KV RECALL IS FASTER WITH SIMILAR SCORES' if similar and speed<=.8
        else 'NO CLEAR ADVANTAGE OVER RAG')

def drift4(rows,earlier):
    out={}
    for a in ('kv_search','kv_correct','full_timed'):
        r=[x for x in rows if x['condition']==a]; b='full' if a=='full_timed' else a
        out[a]=f"{sum(x['answer']==earlier[x['id']][b]['answer'] for x in r)} of {len(r)}"
    return out

def save4(rows,memory,earlier):
    done={r['task'] for r in rows}=={'synthetic','locomo'}
    for name,data in [('answers',rows),('summary',summarize4(rows)),('comparisons',compare4(rows)),('memory',memory)]:
        if data:
            keys=list(dict.fromkeys(k for r in data for k in r))
            with (root/f'{name}.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(data)
    (root/'rows.json').write_text(json.dumps(rows,ensure_ascii=False)); (root/'memory.json').write_text(json.dumps(memory))
    (root/'environment.json').write_text(json.dumps(dict(model='Qwen/Qwen3.5-4B',revision=REVISION,torch=torch.__version__,
        transformers=transformers.__version__,dtype=str(model.dtype),device=torch.cuda.get_device_name(0) if gpu else 'cpu',chunk=C,recent=W,k=K,
        answers=len(rows),agreement_with_test3=drift4(rows,earlier),verdict=verdict4(rows) if done else None)))
    shutil.make_archive(str(root),'zip',root)
