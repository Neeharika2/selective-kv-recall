"""Read saved E4 per-question JSON from a Kaggle results ZIP without GPU inference."""
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
import json
import sys

def audit(path):
    with ZipFile(path) as archive:
        for dataset, count in [('locomo',100), ('custom',50)]:
            member, = [s for s in archive.namelist() if Path(s).name == dataset+'.json']
            rows = json.loads(archive.read(member))
            assert len(rows)==count and len({r['id'] for r in rows})==count
            methods = [r['methods'] for r in rows]
            print(dataset, count, 'questions')
            for name in ['recent','M2_raw','M2_cal','M6','oracle']:
                for m in methods:
                    v=m[name]
                    assert 0 <= v['mass4'] <= v['mass8']+1e-6 <= 1.00001
                    assert v['mass8'] <= m['oracle']['mass8']+1e-6
                    assert m['oracle']['mass8'] <= 2*m['oracle']['mass4']+1e-6
                print(name, *(f'mass@{k} {mean(m[name]["mass"+str(k)] for m in methods):.2%}' for k in (4,8)))
            for name in ['M2_raw','M2_cal']:
                fired=[m[name]['estimate']>=0.20 for m in methods]
                quality=mean(m[name if fire else 'never']['quality'] for m,fire in zip(methods,fired))
                print(name, f'20% gate replay, recall {mean(fired):.2%}, quality {quality:.4f}')
            if dataset=='custom':
                print('First five full-cache predictions and references')
                for r in rows[:5]:
                    print(repr(r['methods']['full']['answer']), repr(r['gold']))

if __name__=='__main__':
    audit(sys.argv[1] if len(sys.argv)>1 else '/kaggle/working/e4-results.zip')
