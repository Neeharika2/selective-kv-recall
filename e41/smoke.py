import json,os,tempfile
from pathlib import Path
tmp=tempfile.TemporaryDirectory()
os.environ['E41_OUT']=tmp.name+'/test'
cells=json.loads((Path(__file__).parent/'kaggle/E41.ipynb').read_text())['cells']
for i in (3,4,5,9): exec(''.join(cells[i]['source']))
assert single_value('ruby or silver','color') is None
assert single_value('it is 1234','code')=='1234'
assert single_value('ruby','color')=='ruby'
assert coverage(torch.tensor([1.,2.,3.]),torch.tensor([.1,.3,.6]))['k50']==1
assert benefit_auc([0,1],[.1,.7])==1
r=custom(0,0)
q=prepare(r['qs'][0])
s=grade(dict(tokens=encode('the badge color for sage lake park is ruby')),q)
assert s['value8']==s['exact32']==0 and s['value32']==1
hist=r['short']+' We checked the chairs.'*455
p=prefill(hist)
n=p[0][0].size(2)
banks,off=banks_for(p,n)
v=rank(p,banks,off,n,q)
scale=(v[0:1]-v[1:]).float()
for dataset,item in [('custom',q),('locomo',prepare(locomo[2]['qs'][0]))]:
    row=evaluate(p,banks,off,n,item,scale,0,0)
    table=summarize(dataset,[row])
    assert len(table)==12 and len(row['answers'])==12
    save_table(root/(dataset+'.csv'),table)
    json.dumps(row,allow_nan=False)
    print(dataset,'passed',n,off,table[2]['mass4'],table[2]['mass8'])
