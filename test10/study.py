LENGTHS=[1,4]; COPY=1536
VARIANTS=[f'{a}_{b}' for b in ('raw','4bit','tc10','tc20') for a in ('ours','closed')]; TEXT=['rag8','rag16']
light_before=plain_attention
def light_attention(module,q,k,v,mask,**kw):
    """For short inputs over a long cache, work on one key head at a time. Same answer, about a quarter of the temporary memory."""
    if q.size(2)>PIECE or k.size(2)<=8192: return light_before(module,q,k,v,mask,**kw)
    g=Q//H; part=lambda h:mask if mask is None or mask.size(1)==1 else mask[:,h*g:(h+1)*g]
    return torch.cat([light_before(module,q[:,h*g:(h+1)*g],k[:,h:h+1],v[:,h:h+1],part(h),**kw)[0] for h in range(H)],2),None
plain_attention=light_attention
def run10(data,earlier,codecs,claim,on_save):
    rows,cells,began=[],[],time.time(); fixed=sum(c.extra_bytes for c in codecs.values())/MiB; empty=used()
    for number,chat in enumerate(data['chats']):
        if not claim(chat['id']): continue
        for times in LENGTHS:
            h,where_dates=joined(data,number,times); ids,off,s,m=layout(h); n=len(ids); when=chunk_dates(where_dates,off,s,m,h); search=better_index(h,off,s,m,when)
            starts=[a for a,_ in off]
            dates=[(a,[i for i in range(max(s,bisect.bisect_left(starts,a)-1),min(s+m*C,bisect.bisect_left(starts,b)+1)) if off[i][0]<b and off[i][1]>a]) for a,b in where_dates]
            prompts={q['id']:encode(q['prompt'])+encode(suffix) for q in chat['qs']}; cell=dict(chat=chat['id'],chats_joined=times,tokens=n)
            def add(q,c,r,peak_mib,**more):
                rows.append(dict(chat=chat['id'],chats_joined=times,id=q['id'],category=NAMES[q['category']],condition=c,question=q['question'],gold=q['gold'],answer=r['answer'],score=score(r['answer'],q['gold'],q['category']),
                    first_token_ms=r['first_token_ms'],total_ms=r['total_ms'],peak_mib=peak_mib,**more))
            try:                                             # the whole chat, now with lighter attention (repairs Test 9)
                reset(True); full=prefill(ids); cell['full_state_mib']=round(size_mib(full))
                for q in chat['qs'][:1]*2: answer_in_place(full,prompts[q['id']],n,tick())
                for q in chat['qs']: reset(); r=answer_in_place(full,prompts[q['id']],n,tick()); add(q,'full',r,peak()-empty)
            except torch.cuda.OutOfMemoryError: cell['full_out_of_memory']=True; print(KIND,chat['id'],times,'whole chat: out of GPU memory',flush=True)
            full=None; reset(True); raw,kept=read_offloaded(ids,s,m); held=size_mib(kept); stores=dict(raw=raw); cell['cpu_mib_raw']=round(raw.host.nbytes/MiB,1); probe=sorted(random.Random(0).sample(range(s,s+m*C),COPY//2)); plain=bare(raw.fetch(probe),probe).float()
            for name,codec in codecs.items():
                t=tick(); stores[name]=Packed(codec,raw.host); cell[f'pack_s_{name}']=round(tick()-t,2); cell[f'cpu_mib_{name}']=round(stores[name].host.nbytes/MiB,1)
                got=stores[name].fetch(probe).float(); cell[f'error_{name}']=[round(float(((got[:,:,b]-plain[:,:,b])**2).sum()/((plain[:,:,b]-plain[:,:,b].mean(0))**2).sum()),4) for b in (0,1)]
            del plain; got=None
            def one(q,c):
                prompt=prompts[q['id']]; reset(); start=used(); t=tick(); ch=search(q['question'],8 if c=='rag8' else 16)
                if c in TEXT: return answer(DynamicCache(config=text_config),ids[:s]+excerpts(ch,when,ids,s)+encode(RECENT)+ids[s+m*C:]+prompt,0,CAP,t),peak()-start,{}
                place,name=c.split('_'); keep={x for j in ch for x in range(s+j*C,s+(j+1)*C)}
                for j in ch: keep|=set(([x for a,x in dates if a<=off[s+j*C][0]] or [[]])[-1])
                a=tick(); cache,pos=bring_back(stores[name],kept,sorted(keep),s,n,place=='closed'); ms=1000*(tick()-a); r=answer(cache,prompt,pos,CAP,t)
                return r,peak()-start+held+(codecs[name].extra_bytes/MiB if name in codecs else 0),dict(copy_ms=ms)
            todo=VARIANTS+TEXT
            for c in todo*2: one(chat['qs'][0],c)
            for a,q in enumerate(chat['qs']):
                k=a%len(todo)
                for c in todo[k:]+todo[:k]: r,p,more=one(q,c); add(q,c,r,p,**more)
            del stores,raw,kept; cells.append(cell); on_save(rows,cells)
            print(KIND,chat['id'],'chats joined',times,'tokens',n,'answers',len(rows),'minutes',round((time.time()-began)/60,1),flush=True)
    return rows,cells
