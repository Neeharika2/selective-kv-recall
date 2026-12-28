from statistics import median

def plan(split,i):
    rec=sample(split,i)
    check_prompt(rec)
    q=prepare(rec['qs'][0])
    ref=frozen[q['id']]
    history=rec['history']
    ids=encode(history)
    n,off=len(ids),ref['off']
    assert ref['split']==split and ref['n']==n and ref['question']==q['question'] and ref['gold']==q['gold']
    assert n+len(q['ids'])+q['limit']<model.config.max_position_embeddings
    system=encode(history.split('<|im_start|>user',1)[0])
    stop=len(system)
    assert ids[:stop]==system and S<stop<=S+C and S+off*C<n
    assert tok.decode(system).endswith('Answer with the requested value only.<|im_end|>\n')
    groups={}
    for method in ('name_field','hybrid'):
        chunks=ref[method]['chunks']
        assert sorted(set(chunks))==chunks and len(chunks)==4 and 0<=chunks[0]<=chunks[-1]<off
        assert set(ref['evidence'])<=set(chunks)
        assert (0 in chunks)==(method=='hybrid')
        original=[t for j in chunks for t in range(S+j*C,S+(j+1)*C)]
        for mode in ('baseline','pinned'):
            selected=sorted(set(original).union(range(S,stop) if mode=='pinned' else ()))
            added=len(selected)-len(original)
            assert added==(stop-S if method=='name_field' and mode=='pinned' else 0)
            if mode=='pinned' or method=='hybrid':
                assert selected[:stop-S]==list(range(S,stop))
            assert max(selected)<S+off*C
            groups[method,mode]=selected
    assert groups['hybrid','baseline']==groups['hybrid','pinned']
    return rec,q,ref,stop,groups

def decode(prefix,n,off,q,selected):
    # Preserve the E4.4 start and tail. Selected positions contain no duplicates.
    start=start_measure()
    cache=DynamicCache()
    idx=torch.tensor(selected,device=device,dtype=torch.long)
    end=S+C*off
    for layer,(k,v) in enumerate(prefix):
        def subset(t):
            return torch.cat((t[:,:,:S],t.index_select(2,idx),t[:,:,end:]),2)
        cache.update(subset(k),subset(v),layer)
    assert cache.get_seq_length()==n-C*off+len(selected)
    ids=torch.tensor([q['ids']],device=device)
    output=[]
    pos=n
    stop='limit'
    for _ in range(q['limit']):
        out=forward(ids,cache,pos)
        pos+=ids.size(1)
        logits=out.logits[:,-1]
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite Qwen3 logits')
        ids=logits.argmax(-1,keepdim=True)
        token=ids.item()
        if token in tok.all_special_ids:
            stop='special_token'
            break
        output.append(token)
    raw=tok.decode(output)
    elapsed,peak=finish_measure(start)
    return grade(dict(tokens=output,raw=raw,stop=stop,decode_ms=elapsed,
                      peak_mib=peak,output_tokens=len(output)),q)

def evaluate(split,i):
    rec,q,ref,sys_len,groups=plan(split,i)
    start=start_measure()
    prefix=prefill(rec['history'])
    elapsed,peak=finish_measure(start)
    n,off=ref['n'],ref['off']
    assert prefix[0][0].size(2)==n
    per_token=sum(t.numel()*t.element_size() for pair in prefix for t in pair)//n
    records=[]
    # Rotate execution order across examples. Decode the identical control twice.
    order=list(groups)
    shift=(i+(2 if split=='fresh' else 0))%4
    for j,(method,mode) in enumerate(order[shift:]+order[:shift]):
        selected=groups[method,mode]
        ans=decode(prefix,n,off,q,selected)
        added=len(selected)-4*C
        records.append(dict(split=split,id=q['id'],category=q['category'],question=q['question'],
            gold=q['gold'],method=method,mode=mode,order=j,chunks=ref[method]['chunks'],
            evidence=ref['evidence'],system_tokens=sys_len,added_tokens=added,
            added_kv_bytes=added*per_token,visible_tokens=n-C*off+len(selected),
            prefill_ms=elapsed,prefill_peak_mib=peak,e44_match=ans['answer32']==ref[method]['answer'],
            **ans))
    return records

def paired(rows):
    ix={(r['id'],r['method'],r['mode']):r for r in rows}
    assert len(ix)==len(rows)
    pairs=[]
    for (uid,m,mode),a in ix.items():
        if mode!='baseline': continue
        b=ix[uid,m,'pinned']
        assert a['chunks']==b['chunks'] and a['question']==b['question']
        pairs.append(dict(split=a['split'],id=uid,method=m,category=a['category'],question=a['question'],
            gold=a['gold'],chunks=a['chunks'],baseline=a['answer32'],pinned=b['answer32'],
            exact_change=b['exact32']-a['exact32'],value_change=b['value32']-a['value32'],
            decode_change_ms=round(b['decode_ms']-a['decode_ms'],3),same_tokens=a['tokens']==b['tokens'],
            baseline_matches_e44=a['e44_match']))
    assert len(pairs)*2==len(rows)
    return pairs

def summarize(rows,pairs):
    table=[]
    for split in ('original','fresh','combined'):
        for m in ('name_field','hybrid'):
            ps=[r for r in pairs if r['method']==m and split in ('combined',r['split'])]
            if not ps: continue
            entry=dict(split=split,method=m,n=len(ps),
                baseline_differences=sum(not r['baseline_matches_e44'] for r in ps),
                changed_outputs=sum(not r['same_tokens'] for r in ps))
            for mode in ('baseline','pinned'):
                g=[r for r in rows if r['method']==m and r['mode']==mode and split in ('combined',r['split'])]
                assert len(g)==len(ps)
                for field in ('value32','exact32','limit32'):
                    entry[mode+'_'+field+'_pct']=round(100*mean(int(r[field]) for r in g),2)
                entry[mode+'_median_ms']=round(median(r['decode_ms'] for r in g),2)
                entry[mode+'_mean_tokens']=round(mean(r['output_tokens'] for r in g),2)
                entry[mode+'_extra_kv_bytes']=mean(r['added_kv_bytes'] for r in g)
            for key in ('exact','value'):
                changes=[r[key+'_change'] for r in ps]
                entry[key+'_wins']=changes.count(1)
                entry[key+'_losses']=changes.count(-1)
                entry[key+'_delta_pp']=round(100*mean(changes),2)
            entry['median_paired_ms_change']=round(median(r['decode_change_ms'] for r in ps),2)
            table.append(entry)
    return table

def save(rows):
    pairs=paired(rows)
    table=summarize(rows,pairs)
    for name,data in [('summary',table),('answers',rows),('pairs',pairs)]:
        with (root/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (root/'rows.json').write_text(json.dumps(rows,allow_nan=False))
    (root/'environment.json').write_text(json.dumps(dict(model='Qwen3-4B',device=device,
        torch=torch.__version__,transformers=transformers.__version__,thinking=False,
        complete=len(rows)==400,source='E4.4 frozen four-chunk selections')))
    print('Saved',shutil.make_archive(str(root.parent/'e45-results'),'zip',root),flush=True)
    return table
