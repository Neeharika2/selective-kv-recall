import shutil

def locate(rec,ref):
    assert rec['id']==ref['id'] and rec['qs'][0]['gold']==ref['gold']
    offsets=tok(rec['history'],add_special_tokens=False,return_offsets_mapping=True).offset_mapping
    assert len(offsets)==ref['n']
    a,b=rec['span']
    chunks=sorted({(i-S)//C for i,(start,end) in enumerate(offsets) if end>a and start<b})
    assert chunks[0]==ref['evidence'] and chunks[-1]<ref['off']
    return chunks

def selections(ref,evidence,k):
    base=ref['top'][:k]
    assert len(set(base))==k and all(0<=i<ref['off'] for i in base)
    assert 0<len(evidence)<=k
    missing=[i for i in evidence if i not in base]
    keep=evidence+[i for i in base if i not in evidence][:k-len(evidence)]
    retained=[i for i in base if i in keep]
    pool=[i for i in range(ref['off']) if i not in base+evidence]
    fillers=random.Random('e42-'+ref['id']).sample(pool,len(missing))
    sets={'M2':base,'forced':keep,'control':retained+fillers}
    assert set(evidence)<=set(keep)
    assert all(len(set(g))==k and len(set(g)-set(base))==len(missing) for g in (keep,sets['control']))
    return {name:tuple(sorted(g)) for name,g in sets.items()}

def evaluate_one(index):
    ref=references[index]
    rec=custom(0,index)
    evidence=locate(rec,ref)
    q=dict(prepare(rec['qs'][0]),limit=32)
    prefix=prefill(rec['history'])
    n=prefix[0][0].size(2)
    off=ref['off']
    assert n==ref['n'] and n+len(q['ids'])+32<model.config.max_position_embeddings
    rows=[]
    def run(groups,k):
        unique=list(dict.fromkeys(groups.values()))
        traces=generate(prefix,n,off,[q]*len(unique),unique)
        answers=dict(zip(unique,traces,strict=True))
        for method,group in groups.items():
            graded=grade(answers[group],q)
            prior=ref['prior'].get(method+str(k) if k else method)
            rows.append(dict(id=q['id'],category=q['category'],question=q['question'],gold=q['gold'],
                method=method,k=k,evidence=evidence,chunks=list(group),covered=set(evidence)<=set(group),
                prior_match=None if prior is None else prior==graded['answer32'],**graded))
    run({'full':tuple(range(off))},0)
    run({'never':()},0)
    for k in (4,8): run(selections(ref,evidence,k),k)
    return rows

def report(rows):
    paired={(r['id'],r['k'],r['method']):r for r in rows}
    assert len(paired)==len(rows)
    summary=[]
    for k,method in dict.fromkeys((r['k'],r['method']) for r in rows):
        group=[r for r in rows if r['method']==method and r['k']==k]
        entry=dict(method=method,k=k or None,n=len(group),covered=sum(r['covered'] for r in group),
                   exact_pct=100*mean(r['exact32'] for r in group),value_pct=100*mean(r['value32'] for r in group),
                   capped=sum(r['limit32'] for r in group),prior_differences=sum(r['prior_match'] is False for r in group))
        if method=='forced':
            for base in ('M2','control'):
                changes=[r['value32']-paired[r['id'],k,base]['value32'] for r in group]
                entry[base+'_wins']=changes.count(1)
                entry[base+'_losses']=changes.count(-1)
                entry[base+'_gain_pp']=100*mean(changes)
        summary.append(entry)
    return summary

def save(rows):
    summary=report(rows)
    for name,data in [('summary',summary),('answers',rows)]:
        with (root/(name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for r in data for key in r)))
            writer.writeheader()
            writer.writerows(data)
    (root/'rows.json').write_text(json.dumps(rows,allow_nan=False))
    (root/'environment.json').write_text(json.dumps(dict(torch=torch.__version__,transformers=transformers.__version__,device=device)))
    print('Saved',shutil.make_archive(str(root.parent/'e42-results'),'zip',root))
    return summary
