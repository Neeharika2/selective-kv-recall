from core import *
from data import custom,locomo_source
import sys
dataset=locomo_source('data/locomo10.json')
assert [sum(len(r['qs']) for r in subset) for subset in (dataset[:2],dataset[2:])]==[435,100]
for i in range(75):
    rec=custom(int(i<25),i if i<25 else i-25)
    n=len(encode(rec['history']))
    assert 8000<=n<=16000 and len(encode(rec['history'][:rec['span'][1]]))<n/2
print('Data validated')
prefix=torch.load(sys.argv[1],weights_only=True)
n=prefix[0][0].size(2)
banks,off=banks_for(prefix,n)
def query(name,gold):return prepare(dict(id='custom-'+name,question=f"What is {name}'s secret color? Reply with one word.",gold=gold,category='color'))
q=query('Ben','yellow')
# Verify log sums and correction on a controlled calibration example.
fit=rank(prefix,banks,off,n,query('Ann','green'))
scale=(fit[:1]-fit[1:]).float()
torch.testing.assert_close(fit[1:]+scale.double(),fit[0:1].expand_as(fit[1:]))
row=evaluate(prefix,banks,off,n,q,scale,0,0)
print('Done',row['true_mu'],row['methods']['M2_cal'])
assert row['methods']['M2_cal']['estimate']==row['methods']['M5_cal']['estimate']
for tag,stat in row['methods'].items():
    if 'mass4' in stat: assert stat['mass4']<=row['methods']['oracle']['mass4']+1e-5
    if 'estimate' in stat: assert abs(stat['estimate']-row['true_mu']-stat['label_error']-stat['probe_shift'])<1e-5
short=custom(0,0)
pref=prefill(short['short'])
print('Short',generate(pref,pref[0][0].size(2),0,[prepare(short['qs'][0])],[[]]))
row.update(history='smoke',short_ok=True)
(root/'smoke.json').write_text(json.dumps([row]))
from metrics import analyze
out=analyze('smoke',[row],root)
assert len(out)==14
assert len(set(custom(1,i)['qs'][0]['question'] for i in range(25))|set(custom(0,i)['qs'][0]['question'] for i in range(50)))==75
past=DynamicCache()
for i,(k,v) in enumerate(prefix): past.update(k,v,i)
model.set_attn_implementation('eager')
out=model(torch.tensor([q['ids']]),past_key_values=past,use_cache=True,output_attentions=True,logits_to_keep=1)
real=torch.stack([w.float().mean((0,1,2))[S:S+off*C] for w in out.attentions]).mean(0).reshape(off,C).sum(-1)
assert abs(float(real.sum())-row['true_mu'])<1e-5
assert real.topk(4).indices.tolist()==row['methods']['oracle']['top']
print('Oracle agrees with direct attention. Data, arithmetic and metric checks passed.')
