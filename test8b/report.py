import json,csv,shutil,numpy as np,pandas as pd
from pathlib import Path
from statistics import mean
root=Path('/kaggle/working/test8b')
PUBLISHED=24.1/38.4        # EpiCache paper, table A3: LoCoMo, Qwen2.5-3B, 4K tokens against full KV
PAIRS=[('ours_block','epi_block'),('ours','epi_full'),('ours_block','epi_block_4k'),('ours','epi_full_4k'),('ours','exact'),('full','ours'),('full','ours_block'),('epi_even_4k','epi_full_4k')]
def report(rows,reps=4000):
    table,compared=[],[]
    for m in dict.fromkeys(r['model'] for r in rows):
        mine=[r for r in rows if r['model']==m]; ix={(r['id'],r['condition']):100*r['score'] for r in mine}; ids=sorted({r['id'] for r in mine}); full=mean(ix[i,'full'] for i in ids)
        for c in dict.fromkeys(r['condition'] for r in mine):
            x=[r for r in mine if r['condition']==c]; s=100*mean(r['score'] for r in x); by=lambda k:round(100*mean([r['score'] for r in x if r['category']==k] or [0]),1)
            table.append(dict(model=m,condition=c,n=len(x),score=round(s,1),share_of_full_pct=round(100*s/full) if full else None,single=by('single-hop'),multi=by('multi-hop'),dates=by('temporal'),tokens_kept=round(mean(r['tokens_kept'] for r in x)),
                says_unknown_pct=round(100*mean('unknown' in r['answer'].lower() for r in x))))
        pick=np.random.default_rng(0).integers(0,len(ids),(reps,len(ids)))
        for a,b in PAIRS:
            d=np.array([ix[i,a]-ix[i,b] for i in ids]); z=d[pick].mean(1); compared.append(dict(model=m,comparison=f'{a} - {b}',points=round(float(d.mean()),1),low=round(float(np.quantile(z,.025)),1),high=round(float(np.quantile(z,.975)),1),wins=int((d>0).sum()),losses=int((d<0).sum())))
    return table,compared
def verdict(table,compared):
    """Rule fixed before the run."""
    t={(r['model'],r['condition']):r for r in table}; c={(r['model'],r['comparison']):r for r in compared}
    share=t['qwen25','epi_block_4k']['share_of_full_pct']/100; same=share>=.5; a,b=(c[m,'ours_block - epi_block']['low']>0 for m in ('qwen25','qwen35'))
    d=('NOT A FAIR COPY OF EPICACHE: make no claim against it' if not same else 'FAIR, AND OURS IS BETTER ON BOTH MODELS AT THE SAME MEMORY' if a and b
       else 'FAIR, BUT OURS IS CLEARLY BETTER ON ONLY ONE MODEL' if a or b else 'FAIR, AND OURS IS NOT CLEARLY BETTER')
    return dict(epicache_share_of_full=dict(ours_version=round(share,2),paper=round(PUBLISHED,2)),decision=d)
