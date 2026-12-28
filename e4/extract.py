from pathlib import Path
import base64, json, csv
from html.parser import HTMLParser
class Table(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows=[]
        self.cell=None
    def handle_starttag(self,tag,attrs):
        if tag=='tr': self.rows.append([])
        if tag in ('th','td'): self.cell=''
    def handle_data(self,text):
        if self.cell is not None:self.cell+=text
    def handle_endtag(self,tag):
        if tag in ('th','td'):
            self.rows[-1].append(self.cell.strip())
            self.cell=None

base=Path(__file__).resolve().parents[1]
dest=base/'results/e4'
n=json.loads((Path.home()/'Downloads/kv-e4-missing-attention.ipynb').read_text())
m=json.loads((base/'e4/kaggle/E4.ipynb').read_text())
assert [''.join(a['source']).strip() for a in n['cells']]==[''.join(a['source']).strip() for a in m['cells']]
def table(i,j):
    p=Table()
    p.feed(''.join(n['cells'][i]['outputs'][j]['data']['text/html']))
    return [dict(zip(p.rows[0][1:],r[1:],strict=True)) for r in p.rows[1:]]
def write(name,rows):
    with (dest/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
all_rows=[]; criteria=[]
for i,ds in [(9,'locomo'),(11,'custom')]:
    data=table(i,1)
    assert len(data)==14
    for r in data:
        if r['mass4']!='NaN':
            assert float(r['mass4'])<=float(next(x['mass4'] for x in data if x['method']=='oracle'))
        all_rows.append(dict(dataset=ds,**r))
    for r in table(i,3):criteria.append(dict(dataset=ds,**r))
    (dest/(ds+'.png')).write_bytes(base64.b64decode(''.join(n['cells'][i]['outputs'][4]['data']['image/png'])))
write('comparison.csv',all_rows)
write('criteria.csv',criteria)
(dest/'examples.txt').write_text('\n'.join(''.join(o.get('text',o.get('data',{}).get('text/plain',[]))) for o in n['cells'][13]['outputs']))
