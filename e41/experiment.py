import shutil
from scipy.stats import rankdata
import numpy as np

colors=set('amber bronze coral jade lilac olive ruby silver teal violet azure ivory beige crimson'.split())

def single_value(text,category):
    words=re.findall(r'\b\w+\b',text.lower())
    found={w for w in words if (w in colors if category=='color' else re.fullmatch(r'\d{4}',w))}
    return next(iter(found)) if len(found)==1 else None

def grade(trace,q):
    custom_task=q['id'].startswith('custom-')
    result=dict(trace)
    for cap in ([8,32] if custom_task else [20]):
        text=tok.decode(trace['tokens'][:cap]).strip().lower().rstrip('.')
        result['answer'+str(cap)]=text
        result['limit'+str(cap)]=len(trace['tokens'])>=cap
        if custom_task:
            result['exact'+str(cap)]=int(text==q['gold'])
            result['value'+str(cap)]=int(single_value(text,q['category'])==q['gold'])
    result['quality']=result['exact32'] if custom_task else quality(text,q)
    return result

def coverage(scores,truth):
    order=scores.argsort(descending=True,stable=True)
    curve=truth[order].double().cumsum(0)/truth.double().sum()
    assert curve[-1].item()>.99999
    return dict(top=order[:8].tolist(),curve=curve.tolist(),k50=int((curve<.5).sum())+1)

def evaluate(prefix,banks,off,n,q,scale,idx,evidence):
    custom_task=q['id'].startswith('custom-')
    q=dict(q,limit=32 if custom_task else 20)
    assert n+len(q['ids'])+q['limit']<model.config.max_position_embeddings
    def batch(groups):
        return [grade(t,q) for t in generate(prefix,n,off,[q]*len(groups),groups)]
    answers={'full':batch([tuple(range(off))])[0],'never':batch([()])[0]}
    scores=rank(prefix,banks,off,n,q,scale=scale)
    truth=rank(prefix,banks,off,n,q,full=True)['oracle']
    scores.update(oracle=truth,recent=torch.arange(off))
    assert 0<float(truth.sum())<=1.00001
    ranks={}
    for name in ['M2_raw','M2_cal','M6','oracle','recent']:
        ranks[name]=coverage(scores[name],truth)
        if name!='recent': ranks[name]['estimate']=float(scores[name].sum())
    for k in (4,8):
        selections={name:tuple(sorted(v['top'][:k])) for name,v in ranks.items()}
        groups=list(dict.fromkeys(selections.values()))
        by_set=dict(zip(groups,batch(groups),strict=True))
        for name,group in selections.items():
            answers[name+str(k)]=by_set[group]
            assert ranks[name]['curve'][k-1]<=ranks['oracle']['curve'][k-1]+1e-6
    return dict(id=q['id'],category=q['category'],question=q['question'],gold=q['gold'],
                n=n,off=off,evidence=evidence,true_mu=float(truth.sum()),ranks=ranks,answers=answers)

def benefit_auc(delta,scores):
    y=np.array(delta)>0
    n=int(y.sum())
    return None if n in (0,len(y)) else float((rankdata(scores)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))

def summarize(dataset,rows):
    custom_task=dataset=='custom'
    metrics=['exact8','exact32','value8','value32','limit8','limit32'] if custom_task else ['quality','limit20']
    table=[]
    for name in ['full','never',*rows[0]['ranks']]:
        ref=name in ('full','never')
        base=dict(dataset=dataset,method=name,n=len(rows))
        if not ref:
            ranks=[r['ranks'][name] for r in rows]
            # A fixed budget may exceed a short history. Cap at the available chunks.
            mean_curve=[mean(v['curve'][min(i,len(v['curve'])-1)] for v in ranks)
                        for i in range(max(r['off'] for r in rows))]
            base.update(mass4=100*mean_curve[3],mass8=100*mean_curve[7],
                        k50_mean_curve=next(i+1 for i,x in enumerate(mean_curve) if x>=.5),
                        median_question_k50=float(np.median([v['k50'] for v in ranks])))
        for k in ([None] if ref else [4,8]):
            key=name if ref else name+str(k)
            ans=[r['answers'][key] for r in rows]
            out=dict(base,k=k)
            out.update({m:100*mean(a[m] for a in ans) for m in metrics})
            if custom_task:
                out['new_value_count']=sum(a['value32'] and not a['value8'] for a in ans)
                out['lost_value_count']=sum(a['value8'] and not a['value32'] for a in ans)
                if not ref:
                    out['record_start_hit']=100*mean(r['evidence'] in r['ranks'][name]['top'][:k] for r in rows)
            if not ref and name!='recent':
                scores=[v['estimate'] for v in ranks]
                fire=[s>=.2 for s in scores]
                out['trigger_pct']=100*mean(fire)
                for metric in (['exact32','value32'] if custom_task else ['quality']):
                    baseline=[r['answers']['never'][metric] for r in rows]
                    delta=[a[metric]-b for a,b in zip(ans,baseline)]
                    out[metric+'_auc']=benefit_auc(delta,scores)
                    out[metric+'_helped']=sum(x>0 for x in delta)
                    out[metric+'_hurt']=sum(x<0 for x in delta)
                    out[metric+'_gate']=100*mean(b+int(f)*d for b,f,d in zip(baseline,fire,delta))
            table.append(out)
    return table

def save_table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)

def finish(dataset,rows):
    table=summarize(dataset,rows)
    save_table(root/(dataset+'-summary.csv'),table)
    save_table(root/(dataset+'-answers.csv'),[dict(id=r['id'],question=r['question'],gold=r['gold'],
        method=m,**a) for r in rows for m,a in r['answers'].items()])
    print('Saved',shutil.make_archive(str(root.parent/'e41-results'),'zip',root))
    import pandas as pd
    from IPython.display import display
    df=pd.DataFrame(table)
    print(dataset,'• coverage of missing attention (%) and chunks to reach 50%')
    display(df[df.k==4][['method','mass4','mass8','k50_mean_curve','median_question_k50']].round(2))
    print('Answer results (%)')
    cols=['exact8','exact32','value8','value32','limit8','limit32','new_value_count','lost_value_count','record_start_hit'] if dataset=='custom' else ['quality','limit20']
    display(df[['method','k']+cols].round(2))
    print('Fixed 20% gate replay • AUC near 0.5 means weak separation')
    for m in (['exact32','value32'] if dataset=='custom' else ['quality']):
        display(df[df.trigger_pct.notna()][['method','k','trigger_pct',m,m+'_gate',m+'_helped',m+'_hurt',m+'_auc']].round(4))
    r=rows[0]
    print(r['question'],'| reference',r['gold'])
    for name,a in r['answers'].items():
        print(name,a.get('answer8',''), '→',a.get('answer32',a.get('answer20')),a['stop'])
    return table
