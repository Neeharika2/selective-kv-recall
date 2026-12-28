import csv, re, json, shutil
from pathlib import Path
from statistics import mean

def ordered_words(answer,gold):
    return re.findall(r"\w+",answer.casefold())==gold.split()

def summarize(reports, folder, smoke=False):
    rows=[]
    for report in reports:
        rr=report['rows']
        assert len(rr)==(4 if smoke else 100)
        assert len({q['question'] for q in rr})==len(rr)
        for q in rr:
            assert len(q['methods'])==15
            assert bool(q['evidence'])==(q['kind'] in ('old','both'))
            for name,m in q['methods'].items():
                assert isinstance(m['answer'],str)
                if name in ('never','full'): continue
                assert len(set(m['top']))==4 and all(0<=i<report['off'] for i in m['top'])
                assert 0<=m['mass']<=q['methods']['oracle']['mass']+1e-5
                if q['evidence']: assert m['hit']==(q['evidence'][0] in m['top'])
        rows.extend(rr)
    out=[]
    for seed,pool in [('pooled',rows)]+[(r['seed'],r['rows']) for r in reports]:
        for kind in ['all','old','resident','both','independent']:
            group=[q for q in pool if kind=='all' or kind==q['kind']]
            for method in group[0]['methods']:
                stats=[q['methods'][method] for q in group]
                ranked=method not in ('never','full')
                old=[s for s in stats if s.get('hit') is not None]
                def pct(xs): return round(100*mean(xs),2) if xs else None
                exact=[m['answer']==q['gold'] for m,q in zip(stats,group)]
                baseline=[q['methods']['M2']['answer']==q['gold'] for q in group]
                e=dict(seed=seed,group=kind,method=method,n=len(group),correct=sum(exact),
                       exact_pct=pct(exact),ordered_words_pct=pct([ordered_words(m['answer'],q['gold']) for m,q in zip(stats,group)]),
                       evidence_n=len(old) if old else None,hits=sum(s['hit'] for s in old) if old else None,
                       evidence_pct=pct([s['hit'] for s in old]),whole_record_pct=pct([s['all_chunks'] for s in old]),
                       mass_pct=pct([s['mass'] for s in stats]) if ranked else None,
                       distinct_sets=len({tuple(sorted(s['top'])) for s in stats}) if ranked and seed!='pooled' else None,
                       label_pct=round(100*reports[0]['widths'][method]/128,4) if method in reports[0]['widths'] else None,
                       gains_vs_M2=sum(x and not b for x,b in zip(exact,baseline)),
                       losses_vs_M2=sum(b and not x for x,b in zip(exact,baseline)))
                out.append(e)
    folder=Path(folder)
    with (folder/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=out[0])
        writer.writeheader()
        writer.writerows(out)
    with (folder/'examples.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','group','question','gold','evidence','method','chunks','answer','correct'])
        for r in reports:
            for q in r['rows']:
                for t,s in q['methods'].items():
                    w.writerow([r['seed'],q['kind'],q['question'],q['gold'],q['evidence'],t,s['top'] if t!='full' else 'all',s['answer'],s['answer']==q['gold']])
    return out
