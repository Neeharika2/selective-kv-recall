import shutil
def evaluate(split,i):
    rec=sample(split,i)
    q=dict(prepare(rec['qs'][0]),limit=32)
    offsets=tok(rec['history'],add_special_tokens=False,return_offsets_mapping=True).offset_mapping
    n=len(offsets)
    assert n+len(q['ids'])+q['limit']<model.config.max_position_embeddings
    prefix=prefill(rec['history'])
    assert n==prefix[0][0].size(2)
    banks,off=banks_for(prefix,n)
    label_bytes=sum(b['labels'].numel()*b['labels'].element_size() for b in banks)
    removed_bytes=sum(b['exact'].numel()*b['exact'].element_size()*2 for b in banks)
    scores=rank(prefix,banks,off,n,q,scale=scale)['M2_cal']
    assert torch.isfinite(scores).all()
    m2=scores.argsort(descending=True,stable=True)[:4].tolist()
    index=index_history(rec['history'],offsets,off)
    choices=automatic(index,q['question'],off,m2)
    # Only the diagnostic reference and scoring below use annotated spans.
    evidence=evidence_for(offsets,rec['span'],off)
    choices['forced']=pick(evidence,m2)
    choices['never']=()
    choices['full']=tuple(range(off))
    results={}
    for size in (0,4,off):
        groups=list(dict.fromkeys(g for g in choices.values() if len(g)==size))
        assert groups and all(len(set(g))==size and all(0<=x<off for x in g) for g in groups)
        traces=generate(prefix,n,off,[q]*len(groups),groups)
        results.update(zip(groups,traces,strict=True))
    costs={'name':len(index),'name_field':len(index),'M2':label_bytes,'hybrid':label_bytes+len(index)}
    return [dict(split=split,id=q['id'],question=q['question'],gold=q['gold'],category=q['category'],
            method=method,chunks=list(group),evidence=evidence,covered=set(evidence)<=set(group),
            same_as_forced=group==choices['forced'],off=off,n=n,index_bytes=costs.get(method),
            removed_kv_bytes=removed_bytes,**grade(results[group],q)) for method,group in choices.items()]

def summarize(rows):
    paired={(r['id'],r['method']):r for r in rows}
    assert len(paired)==len(rows)
    summary=[]
    for split,m in dict.fromkeys((r['split'],r['method']) for r in rows):
        g=[r for r in rows if r['method']==m and r['split']==split]
        diffs=[r['value32']-paired[r['id'],'M2']['value32'] for r in g]
        def pct(k): return round(100*mean(int(r[k]) for r in g),2)
        summary.append(dict(split=split,method=m,n=len(g),covered_pct=pct('covered'),
            value_pct=pct('value32'),exact_pct=pct('exact32'),forced_set_pct=pct('same_as_forced'),
            wins_vs_M2=diffs.count(1),losses_vs_M2=diffs.count(-1),cap_pct=pct('limit32'),
            mean_index_bytes=mean(r['index_bytes'] for r in g) if g[0]['index_bytes'] is not None else None))
    return summary

def save(rows):
    summary=summarize(rows)
    (root/'rows.json').write_text(json.dumps(rows,allow_nan=False))
    (root/'environment.json').write_text(json.dumps(dict(torch=torch.__version__,transformers=transformers.__version__,device=device)))
    for name,data in [('answers',rows),('summary',summary)]:
        with (root/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print('Saved',shutil.make_archive(str(root.parent/'e43-results'),'zip',root),flush=True)
    return summary
