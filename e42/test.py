from pathlib import Path
import os,json
cells=json.loads((Path(__file__).parent/'kaggle/E42.ipynb').read_text())['cells']
for i in range(2,6):exec(''.join(cells[i]['source']))
for i,ref in enumerate(references):
    evidence=locate(custom(0,i),ref)
    for k in (4,8):selections(ref,evidence,k)
print('Validated 100 paired selections')
rows=evaluate_one(0)
for r in rows:print(r['method'],r['k'],r['covered'],r['answer32'])
save(rows)
