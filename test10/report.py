import json,shutil,numpy as np,pandas as pd
from pathlib import Path
from statistics import mean,median
root=Path('/kaggle/working/test10')
STORES=['raw','4bit','tc10','tc20']; ORDER=['full']+[f'{a}_{b}' for b in STORES for a in ('ours','closed')]+['rag8','rag16']
PAIRS=[('closed_raw','ours_raw')]+[(f'{a}_{b}','ours_raw') for b in STORES[1:] for a in ('ours','closed')]+[(f'closed_{b}',f'ours_{b}') for b in STORES[1:]]+[('ours_raw','full'),('closed_raw','rag16'),('closed_raw','rag8'),('ours_tc10','rag16'),('closed_tc10','rag16')]
def report(rows,cells,reps=4000):
    table,compared=[],[]; ix={(r['id'],r['chats_joined'],r['condition']):r for r in rows}; lengths=sorted({r['chats_joined'] for r in rows})
    for t in lengths:
        for c in ORDER:
            x=[r for r in rows if r['chats_joined']==t and r['condition']==c]
            if not x: continue
            name=c.split('_')[-1]; cpu=[z[f'cpu_mib_{name}'] for z in cells if z['chats_joined']==t] if name in STORES else []
            same=[r['answer'].strip().lower()==ix[r['id'],t,'ours_raw']['answer'].strip().lower() for r in x]
            table.append(dict(chats_joined=t,condition=c,n=len(x),score=round(100*mean(r['score'] for r in x),1),right=sum(r['score']>=.5 for r in x),same_answer_as_ours_pct=round(100*mean(same)),cpu_mib=round(mean(cpu)) if cpu else None,
                first_word_ms=round(median(r['first_token_ms'] for r in x)),answer_ms=round(median(r['total_ms'] for r in x)),peak_gpu_mib=round(median(r['peak_mib'] for r in x))))
    for a,b in PAIRS:                       # every question counts once: its average over both lengths
        d=[]
        for i in sorted({r['id'] for r in rows}):
            v=[100*(ix[i,t,a]['score']-ix[i,t,b]['score']) for t in lengths if (i,t,a) in ix and (i,t,b) in ix]
            if len(v)==len(lengths): d.append(mean(v))
        if not d: continue
        d=np.array(d); z=d[np.random.default_rng(0).integers(0,len(d),(reps,len(d)))].mean(1); compared.append(dict(comparison=f'{a} - {b}',n=len(d),points=round(float(d.mean()),1),low=round(float(np.quantile(z,.025)),1),high=round(float(np.quantile(z,.975)),1)))
    return table,compared
def verdict(compared):
    """Rule fixed before the run, on the average of both lengths."""
    c={r['comparison']:r for r in compared}; g=c['closed_raw - ours_raw']; ok=lambda x:x['points']>=-2 and x['low']>=-5
    gaps='CLOSING GAPS HELPS' if g['low']>0 else 'CLOSING GAPS HURTS' if g['high']<0 else 'CLOSING GAPS: NO CLEAR CHANGE'; place='closed' if g['low']>0 else 'ours'
    passed=[k for k in STORES[1:] if ok(c[f'{place}_{k} - ours_raw'])]; ten=[k for k in passed if k!='4bit']
    return dict(gaps=gaps,compression_that_keeps_accuracy=passed,decision=f'{"20X" if "tc20" in ten else "10X"} LESS CPU MEMORY WITH ACCURACY KEPT' if ten else 'ONLY 4-BIT KEEPS ACCURACY (about 3.6x less CPU memory)' if passed else 'NO COMPRESSION KEEPS ACCURACY')
