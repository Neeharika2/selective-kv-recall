FOUR=4096
RUNS=['full','ours','ours_block','epi_block','epi_block_4k','epi_full','epi_full_4k','epi_even_4k','exact','exact_4k']

def keep_even(cache,scores,size):
    """Simplest version: the same number of tokens in every layer and head."""
    new=DynamicCache(config=text_config)
    for i in ATT:
        k,v=cache.layers[i].keys[0],cache.layers[i].values[0]; top=scores[i].topk(min(size,k.size(1)),dim=1).indices.sort(1).values
        take=lambda x:x.gather(1,top[...,None].expand(-1,-1,x.size(-1)))[None]; new.update(take(k).clone(),take(v).clone(),i)
    for i in LIN: new.layers[i]=copy.deepcopy(cache.layers[i])
    return new,None

def run_b(items,embed,weights,on_save=lambda rows:None):
    rows,began=[],time.time()
    for item in items:
        h=item['history']; ids,off,s,m=layout(h); n=len(ids); when=chunk_dates(item['dates'],off,s,m,h); search=better_index(h,off,s,m,when)
        dates=[(a,[i for i in range(s,s+m*C) if off[i][0]<b and off[i][1]>a]) for a,b in item['dates']]
        def visible(q):
            ch=search(q['question'],16); keep=set(positions(ch,s,m,n).tolist())
            for j in ch: keep|=set(([t for a,t in dates if a<=off[s+j*C][0]] or [[]])[-1])
            return torch.tensor(sorted(keep),device=device)
        keeps={q['id']:visible(q) for q in item['qs']}; M=round(mean(len(k) for k in keeps.values())); budget=lambda size:np.maximum(1,np.floor(weights*size)).astype(int)
        full,ours=prefill(ids),our_read(ids,s,M); centres,guides=topics(item,embed); park=lambda x:(moved(x[0],'cpu'),x[1])
        epi={k:[] for k in RUNS if k.startswith('epi')}
        for g in guides:
            sc=run(g,view(full),n,tape=True)
            epi['epi_full'].append(park(keep_best(full,None,sc,budget(M)))); epi['epi_full_4k'].append(park(keep_best(full,None,sc,budget(FOUR)))); epi['epi_even_4k'].append(park(keep_even(full,sc,FOUR)))
            epi['epi_block'].append(park(epi_read(ids,g,budget(M)))); epi['epi_block_4k'].append(park(epi_read(ids,g,budget(FOUR)))); del sc; gc.collect()
        asked=embed(['\nQuery:'+q['question'] for q in item['qs']])
        for number,q in enumerate(item['qs']):
            prompt=encode(q['prompt'])+encode(suffix); topic=int(np.argmax(centres@asked[number])); sc=run(prompt,view(full),n,tape=True)     # the question itself as guide: EpiCache's upper limit
            for c in RUNS:
                valid=None
                if c=='full': cache=full
                elif c.startswith('ours'): cache=view(full if c=='ours' else ours,keeps[q['id']])
                elif c.startswith('exact'): cache,valid=keep_best(full,None,sc,budget(FOUR if c.endswith('4k') else M))
                else: cache,valid=epi[c][topic]; cache=moved(cache,device)
                kept=mean(int(valid[i].sum())/H if valid else cache.layers[i].keys.size(2) for i in ATT); r=solve(cache,valid,prompt,n)
                rows.append(dict(model=KIND,part=item['part'],chat=item['id'],id=q['id'],category=NAMES[q['category']],condition=c,question=q['question'],gold=q['gold'],answer=r['answer'],
                    score=score(r['answer'],q['gold'],q['category']),tokens_kept=round(kept,1),ms=r['ms']))
        del full,ours,epi,cache,valid,sc; gc.collect(); on_save(rows)
        print(KIND,item['id'],'tokens',n,'our size',M,'answers',len(rows),'minutes',round((time.time()-began)/60,1),flush=True)
    return rows
