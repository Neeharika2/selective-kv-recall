import csv, math, json
import numpy as np
from scipy.stats import spearmanr,rankdata

def auc(y,score):
    positives=int(y.sum())
    negatives=len(y)-positives
    if positives*negatives==0: return None
    return float((rankdata(score)[y].sum()-positives*(positives+1)/2)/(positives*negatives))

def rho(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0: return None
    return float(spearmanr(x,y).statistic)

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def analyze(dataset,rows,folder):
    assert len(set(r['id'] for r in rows))==len(rows)
    detail=[]; reliability=[]; summary=[]
    valid=[r for r in rows if r['short_ok'] is not False]
    for r in rows:
        for method,s in r['methods'].items():
            detail.append({**{k:v for k,v in r.items() if k!='methods'},'method':method,**s})
    write_csv(folder/(dataset+'-questions.csv'),detail)
    for scope,sample in [('all',rows)]+([('short_pass',valid)] if dataset=='custom' and valid else []):
        truth=np.array([r['true_mu'] for r in sample])
        recency=np.mean([r['methods']['recent']['mass4'] for r in sample])
        for method in sample[0]['methods']:
            stats=[r['methods'][method] for r in sample]
            entry=dict(dataset=dataset,scope=scope,method=method,n=len(sample),true_mean=truth.mean())
            if 'mass4' in stats[0]:
                for key in ['mass4','mass8','overlap']:
                    entry[key]=np.mean([s[key] for s in stats])
                entry['vs_recent']=entry['mass4']/recency if recency else None
                if stats[0]['hit'] is not None: entry['hit_rate']=np.mean([s['hit'] for s in stats])
            if 'quality' in stats[0]:
                quality=np.array([s['quality'] for s in stats])
                base=np.array([r['methods']['never']['quality'] for r in sample])
                entry.update(quality=quality.mean(),helped=int((quality>base).sum()),
                             hurt=int((quality<base).sum()),unchanged=int((quality==base).sum()))
            if 'estimate' in stats[0]:
                est=np.array([s['estimate'] for s in stats])
                entry.update(est_mean=est.mean(),bias=(est-truth).mean(),mae=np.abs(est-truth).mean(),
                             spearman=rho(est,truth),auc05=auc(truth>=.05,est),auc10=auc(truth>=.10,est),
                             label_mae=np.mean([abs(s['label_error']) for s in stats]),
                             probe_mae=np.mean([abs(s['probe_shift']) for s in stats]),
                             trigger_at_020=np.mean(est>=.20))
                if 'quality' in stats[0]: entry['benefit_auc']=auc(quality>base,est)
                bins=np.clip((est*10).astype(int),0,9)
                for k in range(10):
                    match=bins==k
                    reliability.append(dict(dataset=dataset,scope=scope,method=method,lower=k/10,n=int(match.sum()),
                        estimated=est[match].mean() if match.any() else None,actual=truth[match].mean() if match.any() else None))
                if method=='M2_cal':
                    entry['H2_screen']=bool(entry['mass4']>=.50 and entry['mass4']>=2*recency and
                                           entry['spearman'] is not None and entry['spearman']>=.60)
            summary.append(entry)
    write_csv(folder/(dataset+'-summary.csv'),summary)
    write_csv(folder/(dataset+'-bins.csv'),reliability)
    return summary

def plot_estimates(rows,dataset,folder):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharex=True,sharey=True)
    y=np.array([r['true_mu'] for r in rows])
    keys=['M2_raw','M2_cal','M6']
    lim=max(y.max(),max(r['methods'][m]['estimate'] for r in rows for m in keys))*1.06
    for ax,tag,title in zip(axes,keys,['Original estimates','Calibrated estimates','Exact keys, resident queries']):
        x=np.array([r['methods'][tag]['estimate'] for r in rows])
        ax.plot([0,lim],[0,lim],'--',color='gray')
        ax.scatter(x,y,s=20,alpha=.65,color='#086c71')
        for k in range(10):
            mask=np.clip((x*10).astype(int),0,9)==k
            if mask.any(): ax.scatter(x[mask].mean(),y[mask].mean(),s=60,marker='D',color='#be5305')
        ax.set(title=title,xlabel='Estimated share',xlim=(0,lim),ylim=(0,lim))
    axes[0].set_ylabel('Full-history share')
    fig.suptitle(dataset+' · Each point is a question. Diamonds show bin means.')
    fig.tight_layout()
    fig.savefig(folder/(dataset+'-calibration.png'),dpi=140)
    plt.show()
