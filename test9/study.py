import bisect
PLAIN=PIECE                       # attention always works in small pieces, so its scratch memory stays small for every method
LENGTHS=[1,2,4]; READ=1536; FEW=5; STAGE=4096  # chats joined together, tokens that stay on the GPU while ours reads, questions for load_all
SMALL=['ours','rag8','rag16','ragchat16']
MiB=2**20
def joined(data,number,times):
    """The chat we ask about comes first and other chats follow, so its facts get older as the history grows."""
    h,dates=data['head'],[]
    for k in range(times):
        c=data['chats'][(number+k)%len(data['chats'])]; at=len(h)+(1 if k else 0); h+=('\n' if k else '')+c['body']; dates+=[[a+at,b+at] for a,b in c['dates']]
    return h,dates
def linear_copy(cache): return {i:copy.deepcopy(cache.layers[i]) for i in LIN}
def size_mib(cache):
    n=sum(cache.layers[i].keys.nbytes+cache.layers[i].values.nbytes for i in ATT)
    for i in LIN:
        for name in ('recurrent_states','conv_states'):
            x=getattr(cache.layers[i],name); n+=sum(v.nbytes for v in (x.values() if isinstance(x,dict) else x))
    return n/MiB
class Store:
    """Attention KV in CPU memory, one row per token, so any set of tokens can be fetched."""
    def __init__(self,n):
        d=getattr(text_config,'head_dim',None) or text_config.hidden_size//Q
        self.host=torch.empty((n,len(ATT),2,H,d),dtype=model.dtype,pin_memory=gpu); self.stage=torch.empty((STAGE,len(ATT),2,H,d),dtype=model.dtype,pin_memory=gpu)
    def save(self,cache,at,size):
        for a,i in enumerate(ATT):                       # one layer at a time, so the GPU never needs a second full copy
            for b,x in enumerate((cache.layers[i].keys,cache.layers[i].values)): self.host[at:at+size,a,b].copy_(x[0,:,-size:].transpose(0,1))
    def fetch(self,where):
        k=len(where); assert k<=STAGE; torch.index_select(self.host,0,torch.tensor(where),out=self.stage[:k]); return self.stage[:k].to(device,non_blocking=True)
def read_offloaded(ids,s,m):
    """Read in blocks. All KV goes to the CPU at once. The GPU keeps the system message and the newest tokens."""
    n=len(ids); store,cache,pos=Store(n),DynamicCache(config=text_config),0
    for at in range(0,n,BLOCK):
        block=ids[at:at+BLOCK]
        for part in torch.tensor([block],device=device).split(1024,1): forward(part,cache,pos); pos+=part.size(1)
        store.save(cache,at,len(block))
        for i in ATT:
            l=cache.layers[i]
            for name in ('keys','values'):
                x=getattr(l,name)
                if x.size(2)>READ: setattr(l,name,torch.cat([x[:,:,:s],x[:,:,-(READ-s):]],2))
    tail=n-s-m*C; assert tail<=READ-s
    for i in ATT:
        l=cache.layers[i]
        for name in ('keys','values'): x=getattr(l,name); setattr(l,name,torch.cat([x[:,:,:s],x[:,:,-tail:]],2))
    return store,cache
def recall(store,kept,where,s):
    """The chosen old tokens return from the CPU to their original order, between the system message and the recent part."""
    x=store.fetch(where); new=DynamicCache(config=text_config)
    for a,i in enumerate(ATT):
        parts=[]
        for b,name in enumerate(('keys','values')): old=getattr(kept.layers[i],name); parts.append(torch.cat([old[:,:,:s],x[:,a,b].transpose(0,1)[None],old[:,:,s:]],2))
        new.update(*parts,i)
    for i in LIN: new.layers[i]=copy.deepcopy(kept.layers[i])
    return new
def answer_in_place(cache,prompt,n,began):
    """Answer on the full cache without copying it, then undo."""
    before=linear_copy(cache); r=answer(cache,prompt,n,CAP,began)
    for i in ATT: l=cache.layers[i]; l.keys,l.values=l.keys[:,:,:n],l.values[:,:,:n]
    for i in LIN: cache.layers[i]=before[i]
    return r
def excerpts(chunks,when,ids,s):
    out,last=encode(INTRO),None
    for a,j in enumerate(chunks):
        out+=(encode(GAP) if a else [])+(encode(when[j]+'\n') if when[j]!=last else [])+ids[s+j*C:s+(j+1)*C]; last=when[j]
    return out
def reset(clear=False):
    gc.collect()
    if gpu:
        if clear: torch.cuda.empty_cache()       # only before reading a chat, so it never slows a timed answer
        torch.cuda.reset_peak_memory_stats()
def run9(data,earlier,claim,on_save):
    rows,cells,began=[],[],time.time(); empty=used()
    for number,chat in enumerate(data['chats']):
        if not claim(chat['id']): continue
        for times in LENGTHS:
            h,where_dates=joined(data,number,times); ids,off,s,m=layout(h); n=len(ids); when=chunk_dates(where_dates,off,s,m,h)
            t=time.perf_counter(); search=better_index(h,off,s,m,when); index_s=time.perf_counter()-t
            starts=[a for a,_ in off]
            dates=[(a,[i for i in range(max(s,bisect.bisect_left(starts,a)-1),min(s+m*C,bisect.bisect_left(starts,b)+1)) if off[i][0]<b and off[i][1]>a]) for a,b in where_dates]
            prompts={q['id']:encode(q['prompt'])+encode(suffix) for q in chat['qs']}; cell=dict(chat=chat['id'],chats_joined=times,tokens=n,index_s=round(index_s,2),text_kib=round(len(h.encode())/1024))
            def add(q,c,r,peak_mib,**more):
                rows.append(dict(chat=chat['id'],chats_joined=times,id=q['id'],category=NAMES[q['category']],condition=c,question=q['question'],gold=q['gold'],answer=r['answer'],score=score(r['answer'],q['gold'],q['category']),
                    read_tokens=r['read_tokens'],first_token_ms=r['first_token_ms'],total_ms=r['total_ms'],peak_mib=peak_mib,**more))
            # ---- whole chat on the GPU
            try:
                reset(True); t=tick(); full=prefill(ids); cell.update(full_read_s=round(tick()-t,1),full_read_peak_mib=round(peak()-empty),full_state_mib=round(size_mib(full)))
                for _ in range(2): answer_in_place(full,prompts[chat['qs'][0]['id']],n,tick())      # warm up
                for q in chat['qs']: reset(); r=answer_in_place(full,prompts[q['id']],n,tick()); add(q,'full',r,peak()-empty)
                # the same whole cache kept on the CPU and copied back for every question
                pin=lambda x:x.contiguous().cpu().pin_memory() if gpu else x.clone(); everything={i:(pin(full.layers[i].keys),pin(full.layers[i].values)) for i in ATT}; states=linear_copy(full); del full
                for q in chat['qs'][:FEW]:
                    reset(); t=tick(); cache=DynamicCache(config=text_config)
                    for i in ATT: cache.update(*(x.to(device,non_blocking=True) for x in everything[i]),i)
                    for i in LIN: cache.layers[i]=copy.deepcopy(states[i])
                    copy_ms=1000*(tick()-t); r=answer(cache,prompts[q['id']],n,CAP,t); add(q,'load_all',r,peak()-empty,copy_ms=copy_ms); del cache
                del everything,states
            except torch.cuda.OutOfMemoryError: cell['full_out_of_memory']=True; print(KIND,chat['id'],times,'whole chat: out of GPU memory',flush=True)
            full=everything=states=cache=None
            # ---- ours and RAG, with nothing else on the GPU
            reset(True); t=tick(); store,kept=read_offloaded(ids,s,m); held=size_mib(kept)
            cell.update(ours_read_s=round(tick()-t,1),ours_read_peak_mib=round(peak()-empty),ours_state_mib=round(held,1),ours_cpu_mib=round(store.host.nbytes/MiB))
            def one(q,c):
                """Everything from the question to the answer is timed, including the search."""
                prompt=prompts[q['id']]; reset(); start=used(); t=tick(); k=8 if c=='rag8' else 16; ch=search(q['question'],k); found=1000*(time.perf_counter()-t)
                if c=='ours':
                    keep={x for j in ch for x in range(s+j*C,s+(j+1)*C)}
                    for j in ch: keep|=set(([x for a,x in dates if a<=off[s+j*C][0]] or [[]])[-1])
                    a=tick(); cache=recall(store,kept,sorted(keep),s); moved_ms=1000*(tick()-a); r=answer(cache,prompt,n,CAP,t)
                    more=dict(copy_ms=moved_ms,visible_tokens=len(keep)+kept.layers[ATT[0]].keys.size(2))
                elif c=='ragchat16': cache=view(kept); text=encode('\n')+excerpts(ch,when,ids,s)+encode('\n\n'); r=answer(cache,text+prompt,n,CAP,t); more={}
                else: cache=DynamicCache(config=text_config); r=answer(cache,ids[:s]+excerpts(ch,when,ids,s)+encode(RECENT)+ids[s+m*C:]+prompt,0,CAP,t); more={}
                return r,peak()-start+(held if c in ('ours','ragchat16') else 0),dict(more,search_ms=found)
            for c in SMALL*2: one(chat['qs'][0],c)            # warm up
            for a,q in enumerate(chat['qs']):
                for c in SMALL[a%4:]+SMALL[:a%4]: r,p,more=one(q,c); add(q,c,r,p,**more)
            del store,kept; cells.append(cell); on_save(rows,cells)
            print(KIND,chat['id'],'chats joined',times,'tokens',n,'answers',len(rows),'minutes',round((time.time()-began)/60,1),flush=True)
    return rows,cells
