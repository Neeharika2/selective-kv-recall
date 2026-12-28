"""Produce the same CSV for both the Kaggle and local runs."""
import csv
import json
from pathlib import Path
from statistics import mean

def summarize_e3(directory):
    output=[]
    for dataset in ('pilot','mixed'):
        path=Path(directory)/(dataset+'.json')
        report=json.loads(path.read_text())
        rows=report['rows']
        assert len(rows)==(10 if dataset=='pilot' else 100)
        assert len({r['question'] for r in rows})==len(rows)
        for kind in ['all','old','resident','both','independent']:
            group=[r for r in rows if kind=='all' or r['kind']==kind]
            if not group or (dataset=='pilot' and kind!='all'): continue
            print(dataset,kind,len(group),'questions')
            for name in group[0]['methods']:
                correct=sum(r['methods'][name]['answer']==r['gold'] for r in group)
                ranked=name not in ('never','full')
                entries=[r['methods'][name] for r in group] if ranked else []
                for e in entries:
                    assert len(set(e['top']))==4 and all(0<=j<report['off'] for j in e['top'])
                    assert 0<=e['mass']<=1.00001
                hits=[e['hit'] for e in entries if e['hit'] is not None]
                def pct(values):
                    return round(100*mean(values),2) if values else None
                summary=dict(dataset=dataset,group=kind,method=name,correct=correct,n=len(group),
                    accuracy_pct=round(100*correct/len(group),2),hit_count=sum(hits) if hits else None,
                    evidence_n=len(hits) if hits else None,hit_pct=pct(hits),
                    all_evidence_pct=pct([e['all_chunks'] for e in entries if e['hit'] is not None]),
                    mass_pct=pct([e['mass'] for e in entries]),
                    distinct_sets=len({tuple(sorted(e['top'])) for e in entries}) if entries else None,
                    label_pct=report['widths'][name]*100/128 if name in report['widths'] else None)
                output.append(summary)
                print(name,correct,'correct | evidence %',summary['hit_pct'],'| mass %',summary['mass_pct'])
    with (Path(directory)/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    return output

if __name__=='__main__' and 'get_ipython' not in globals():
    import sys
    summarize_e3(sys.argv[1])
