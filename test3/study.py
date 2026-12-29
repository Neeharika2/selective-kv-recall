# Fixed before the run. Four chunks per question for every method.
GENERIC=['What did they talk about?','What happened next?','Can you tell me more?','What was said earlier?',
         'Who was involved?','When did that happen?','Where did it take place?','Why was it important?']
CANDIDATES=['labels_fixed','two_step']
NEW=['first','bm25','labels_fixed','two_step']                             # answered here on both datasets
SYNTH=['full','removed','random','evidence','labels','oracle']+NEW         # new data needs every condition
COPIED=['full','removed','random','evidence','labels','oracle']            # LoCoMo answers from Tests 1 and 2

def chunk_scores(tape,banks,bank,tokens):
    t=torch.tensor(tokens,device=device)
    return sum(share(q,b['resident'],k,b[bank],t) for (q,k),b in zip(tape,banks)).mean(0).cpu()/len(banks)

def correct(x,usual):
    """How much more attention than this chunk gets for just any question."""
    return torch.log(x+1e-9)-torch.log(usual+1e-9)

def best(scores,k,skip=()):
    s=scores.clone()
    if skip: s[list(skip)]=-torch.inf
    return torch.argsort(s,descending=True,stable=True)[:k].tolist()

def with_chunks(b,chunks):
    """The same bank, with some chunks now visible to the question."""
    extra=b['exact'][:,chunks].flatten(1,2)
    return dict(b,resident=torch.cat([b['resident'],extra],1))

def template(locomo,question): return (PROMPTS['short'].format(question) if locomo else question)+suffix

def select(full,banks,usual,texts,prompt,ask,question,s,m,n):
    base=positions([],s,m,n)
    near=probe(view(full,base),prompt,n)
    raw={b:chunk_scores(near,banks,b,ask) for b in ('labels','exact')}
    pair=bm25(texts,question,2)
    # Step 2: the question reads the two text-search chunks, then attention picks two more.
    read=probe(view(full,positions(pair,s,m,n)),prompt,n)
    seen=[with_chunks(b,pair) for b in banks]
    after={b:chunk_scores(read,seen,b,ask) for b in ('labels','exact')}
    far=chunk_scores(probe(view(full),prompt,n),banks,'exact',ask)
    picks=dict(first=list(range(K)),bm25=bm25(texts,question),labels=best(raw['labels'],K),oracle=best(far,K),
        labels_fixed=best(correct(raw['labels'],usual['labels']),K),
        two_step=pair+best(correct(after['exact'],usual['exact']),K-2,pair),
        # Not answered, only checked for whether they find the evidence.
        labels_minus=best(raw['labels']-usual['labels'],K),exact=best(raw['exact'],K),
        exact_fixed=best(correct(raw['exact'],usual['exact']),K),
        two_step_labels=pair+best(correct(after['labels'],usual['labels']),K-2,pair),
        two_step_raw=pair+best(after['exact'],K-2,pair))
    return {k:sorted(v) for k,v in picks.items()}

def run3(items,earlier,on_save=lambda rows,ranks:None):
    rows,ranks,began=[],[],time.time()
    for number,item in enumerate(items):
        locomo=item['task']=='locomo'
        ids,off,s,m=layout(item['history']); n=len(ids)
        full=prefill(ids); banks=build_banks(full,s,m)
        texts=tok.batch_decode([ids[s+j*C:s+(j+1)*C] for j in range(m)])
        usual={b:0 for b in ('labels','exact')}
        for g in GENERIC:
            p,sets=token_sets(template(locomo,g),g)
            tape=probe(view(full,positions([],s,m,n)),p,n)
            for b in usual: usual[b]=usual[b]+chunk_scores(tape,banks,b,sets['question'])/len(GENERIC)
        for q in item['qs']:
            ev=evidence_chunks(q['spans'],off,s,m); good,control=choose(q['id'],ev,m)
            prompt,sets=token_sets(template(locomo,q['question']),q['question'])
            picks=select(full,banks,usual,texts,prompt,sets['question'],q['question'],s,m,n)
            common=dict(task=item['task'],history=item['id'],id=q['id'],category=NAMES[q['category']] if locomo else q['category'],
                wording=q.get('wording','natural'))
            for x,c in picks.items():
                ranks.append(dict(common,selector=x,chunks=c,evidence=ev,chunks_in_chat=m,
                    covered=int(bool(ev) and set(ev)<=set(c)),hit=int(bool(set(ev)&set(c)))))
            picks.update(evidence=good,random=control,removed=[],full=None)
            if locomo:
                for c in COPIED:
                    o=earlier[q['id']][c]
                    rows.append(dict(common,condition=c,question=q['question'],gold=q['gold'],answer=o['answer'],score=o['score'],
                        chunks=o['chunks'],old_evidence=bool(ev),visible_kv_mib=o['visible_kv_mib'],source='earlier'))
            done={}
            for name in (NEW if locomo else SYNTH):
                c=picks[name]; key='all' if c is None else tuple(c)
                if key not in done:
                    cache=view(full,None if c is None else positions(c,s,m,n))
                    kv=sum(cache.layers[i].keys.nbytes+cache.layers[i].values.nbytes for i in ATT)/2**20
                    done[key]=(*decode(cache,prompt,n,CAP if locomo else 32),kv)
                answer,stop,size,kv=done[key]
                rows.append(dict(common,condition=name,question=q['question'],gold=q['gold'],answer=answer,
                    score=grade(item['task'],q,answer),chunks=c,old_evidence=bool(ev),visible_kv_mib=round(kv,2),source='test3'))
        del full,banks
        on_save(rows,ranks)
        if number<2 or number%10==9 or locomo:
            print(item['id'],'answers',len(rows),'minutes',round((time.time()-began)/60,1),flush=True)
    return rows,ranks

def groups(rows):
    """Main groups, then synthetic questions split by wording."""
    yield 'synthetic',usable(rows,'synthetic')
    yield 'locomo',usable(rows,'locomo')
    for w in ('same','reworded'): yield f'synthetic, {w} words',[r for r in usable(rows,'synthetic') if r['wording']==w]

def summarize3(rows,ranks):
    out=[]
    for g,ok in groups(rows):
        ids={r['id'] for r in ok}
        for c in SYNTH:
            r=[x for x in ok if x['condition']==c]; z=[x for x in ranks if x['id'] in ids and x['selector']==c]
            if r: out.append(dict(group=g,condition=c,n=len(r),score=round(100*mean(x['score'] for x in r),2),
                all_evidence_found=round(100*mean(x['covered'] for x in z),1) if z else None,
                some_evidence_found=round(100*mean(x['hit'] for x in z),1) if z else None,
                different_choices=len({tuple(x['chunks']) for x in z}) if z else None,
                visible_kv_mib=round(mean(x['visible_kv_mib'] for x in r),1)))
    return out

def finding(rows,ranks):
    out=[]
    for g,ok in groups(rows):
        ids={r['id'] for r in ok}
        for x in dict.fromkeys(r['selector'] for r in ranks):
            z=[r for r in ranks if r['id'] in ids and r['selector']==x]
            if z: out.append(dict(group=g,selector=x,n=len(z),all_evidence_found=round(100*mean(r['covered'] for r in z),1),
                some_evidence_found=round(100*mean(r['hit'] for r in z),1)))
    return out

def compare3(rows):
    out=[]
    pairs=[('labels_fixed','bm25'),('two_step','bm25'),('labels_fixed','labels'),('labels_fixed','first'),('labels','first'),
           ('bm25','first'),('bm25','removed'),('evidence','bm25'),('evidence','two_step'),('full','bm25')]
    for g,ok in groups(rows):
        ix={(x['id'],x['condition']):100*x['score'] for x in ok}; ids=sorted({i for i,_ in ix})
        if not ids: continue
        for a,b in pairs:
            d=[ix[i,a]-ix[i,b] for i in ids]; rng=random.Random(0)
            boot=sorted(mean(rng.choices(d,k=len(d))) for _ in range(4000))
            # 97.5% intervals because two candidates each get a chance to beat text search.
            out.append(dict(group=g,comparison=f'{a} - {b}',n=len(d),points=round(mean(d),2),low=round(boot[50],2),
                high=round(boot[3949],2),wins=sum(x>0 for x in d),losses=sum(x<0 for x in d)))
    return out

def verdict3(rows):
    """Rule fixed before the run."""
    c={(x['group'],x['comparison']):x for x in compare3(rows)}; res={}
    for x in CANDIDATES:
        real,made=c['locomo',f'{x} - bm25'],c['synthetic',f'{x} - bm25']
        res[x]=dict(real_chat_points=real['points'],real_chat_low=real['low'],synthetic_points=made['points'],
            beats_text_search=real['low']>0 and made['points']>=-5)
    won=[x for x in CANDIDATES if res[x]['beats_text_search']]
    res['decision']=('USE '+max(won,key=lambda x:res[x]['real_chat_points'])) if won else 'USE TEXT SEARCH (bm25) and stop changing labels'
    return res

def drift3(rows,earlier):
    e=[r for r in rows if r['task']=='locomo' and r['condition']=='bm25']
    return dict(n=len(e),same_chunks=sum(r['chunks']==earlier[r['id']]['bm25']['chunks'] for r in e),
        same_answers=sum(r['answer']==earlier[r['id']]['bm25']['answer'] for r in e))

def save3(rows,ranks):
    both={r['task'] for r in rows}=={'synthetic','locomo'}
    for name,data in [('answers',rows),('ranks',ranks),('summary',summarize3(rows,ranks)),('comparisons',compare3(rows)),('finding',finding(rows,ranks))]:
        if data:
            with (root/f'{name}.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    (root/'rows.json').write_text(json.dumps(rows,ensure_ascii=False)); (root/'ranks.json').write_text(json.dumps(ranks))
    (root/'environment.json').write_text(json.dumps(dict(model='Qwen/Qwen3.5-4B',revision=REVISION,torch=torch.__version__,
        transformers=transformers.__version__,dtype=str(model.dtype),chunk=C,recent=W,k=K,answers=len(rows),
        verdict=verdict3(rows) if both else None)))
    shutil.make_archive(str(root),'zip',root)
