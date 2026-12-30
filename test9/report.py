import json,shutil,numpy as np,pandas as pd
from pathlib import Path
from statistics import mean,median
root=Path('/kaggle/working/test9')
ORDER=['full','load_all','ours','rag8','rag16','ragchat16']; RAG=ORDER[3:]
def report(rows,cells,reps=4000):
    table,compared=[],[]
    for t in sorted({r['chats_joined'] for r in rows}):
        mine=[r for r in rows if r['chats_joined']==t]; ix={(r['id'],r['condition']):100*r['score'] for r in mine}
        for c in ORDER:
            x=[r for r in mine if r['condition']==c]
            if x: table.append(dict(chats_joined=t,condition=c,n=len(x),score=round(100*mean(r['score'] for r in x),1),right=sum(r['score']>=.5 for r in x),first_word_ms=round(median(r['first_token_ms'] for r in x)),
                answer_ms=round(median(r['total_ms'] for r in x)),peak_gpu_mib=round(median(r['peak_mib'] for r in x)),tokens_read=round(median(r['read_tokens'] for r in x))))
        for b in ['full']+RAG:
            ids=sorted({i for i,c in ix if c==b}&{i for i,c in ix if c=='ours'})
            if not ids: continue
            d=np.array([ix[i,'ours']-ix[i,b] for i in ids]); z=d[np.random.default_rng(0).integers(0,len(d),(reps,len(d)))].mean(1)
            compared.append(dict(chats_joined=t,comparison=f'ours - {b}',n=len(d),points=round(float(d.mean()),1),low=round(float(np.quantile(z,.025)),1),high=round(float(np.quantile(z,.975)),1)))
    reading=pd.DataFrame(cells).drop(columns=['chat']).groupby('chats_joined').mean(numeric_only=True).round(1).reset_index().to_dict('records')
    return table,compared,reading
def verdict(table,compared,reading):
    """Rule fixed before the run, applied to the longest history."""
    t=max(r['chats_joined'] for r in table); x={r['condition']:r for r in table if r['chats_joined']==t}; c={r['comparison']:r for r in compared if r['chats_joined']==t}; g=next(r for r in reading if r['chats_joined']==t)
    if 'full' not in x: return dict(decision='THE WHOLE CHAT DID NOT FIT, so there is no reference score at this length')
    peak=max(x['ours']['peak_gpu_mib'],g['ours_read_peak_mib'])/max(x['full']['peak_gpu_mib'],g['full_read_peak_mib']); speed=x['ours']['first_word_ms']/min(x[r]['first_word_ms'] for r in RAG)
    checks=dict(accuracy=c['ours - full']['points']>=-5,memory=peak<=.5,speed=speed<=.8)
    return dict(ours_minus_full=c['ours - full']['points'],peak_memory_vs_full=round(peak,2),first_word_vs_fastest_rag=round(speed,2),checks=checks,
        decision='ALL THREE GOALS MET' if all(checks.values()) else 'NOT ALL GOALS MET, failed: '+', '.join(k for k,v in checks.items() if not v))
