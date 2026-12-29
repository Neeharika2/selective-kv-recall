"""CPU checks with tiny random weights. Confirms the cache surgery is exact. No benchmark scores."""
import copy,csv,json,os,random,re,shutil,sys,tempfile,time
from collections import Counter
from pathlib import Path
from statistics import mean
import torch,transformers
from transformers import AutoTokenizer,DynamicCache,Qwen3_5Config,Qwen3_5ForCausalLM,Qwen3_5ForConditionalGeneration
from data import locomo,synthetic
torch.set_grad_enabled(False); torch.manual_seed(0); torch.set_num_threads(4)
here=Path(__file__).resolve().parent; device='cpu'; REVISION='test'
tmp=Path(tempfile.mkdtemp()); root=tmp/'q35'; root.mkdir()
tok=AutoTokenizer.from_pretrained(os.environ['QWEN35_TOKENIZER'])
cfg=json.loads((Path(os.environ['QWEN35_TOKENIZER'])/'config.json').read_text())
cfg['text_config'].update(hidden_size=32,intermediate_size=64,num_hidden_layers=8,layer_types=cfg['text_config']['layer_types'][:8],
    num_attention_heads=4,num_key_value_heads=2,head_dim=16,linear_key_head_dim=8,linear_value_head_dim=8,
    linear_num_key_heads=2,linear_num_value_heads=4,dtype='float32')
cfg['vision_config'].update(depth=1,hidden_size=32,intermediate_size=64,num_heads=2,out_hidden_size=32)
whole=Qwen3_5ForConditionalGeneration(Qwen3_5Config(**cfg)).eval().float()
whole.save_pretrained(tmp/'m')
model,info=Qwen3_5ForCausalLM.from_pretrained(tmp/'m',dtype=torch.float32,attn_implementation='sdpa',output_loading_info=True)
assert not info['missing_keys'],info['missing_keys']
model=model.eval(); text_config=model.config
exec((here/'prompt.py').read_text())
r1=(here.parent/'r1/study.py').read_text(); exec(r1[:r1.index('def encode(')]); exec((here/'study.py').read_text())
x=torch.tensor([encode('The text-only loader must match the full checkpoint.')])
assert torch.allclose(whole(input_ids=x).logits,model(input_ids=x).logits,atol=1e-5); print('1 text-only loading OK')

items=synthetic()+locomo()
none=0
for it in items:
    ids,off,s,m=layout(it['history'])
    assert ids==encode(it['history']) and tok.decode(ids[:s]).endswith('<|im_start|>user\n')
    for q in it['qs']:
        ev=evidence_chunks(q['spans'],off,s,m); good,control=choose(q['id'],ev,m)
        assert len(good)==len(control)>=K and not set(ev)&set(control) and set(ev)<=set(good)
        none+=not ev
        if it['task']=='synthetic':
            assert q['gold'] in tok.decode([ids[t] for j in ev for t in range(s+j*C,s+j*C+C)])
print('2 evidence and controls OK. Questions with no old evidence:',none)

it=items[0]; ids,off,s,m=layout(it['history'][:9000]); n=len(ids); full=prefill(ids)
prompt=encode('What is the badge color?'+suffix); p=torch.tensor([prompt])
direct=model(input_ids=torch.tensor([ids+prompt]),use_cache=False,logits_to_keep=1).logits[:,-1]
assert torch.allclose(direct,forward(p,view(full),n),atol=2e-4); print('3 full view equals uncached run OK')

# Physically dropping KV must equal hiding the same positions with a mask.
keep=positions([1,4],s,m,n); cut=forward(p,view(full,keep),n)
L=len(prompt); mask=torch.full((1,1,L,n+L),float('-inf')); mask[...,keep]=0
mask[0,0,:,n:]=torch.full((L,L),float('-inf')).triu(1)
hidden=forward(p,view(full),n,attention_mask=dict(full_attention=mask,linear_attention=None))
assert torch.allclose(cut,hidden,atol=2e-4); assert not torch.allclose(cut,direct,atol=2e-4)
print('4 removed KV equals masked KV OK')

before=[(l.recurrent_states[0].clone(),l.conv_states[0].clone()) for l in (full.layers[i] for i in LIN)]
a=decode(view(full,keep),prompt,n,5); b=decode(view(full,keep),prompt,n,5); assert a==b
for i,(r,c) in zip(LIN,before): assert torch.equal(full.layers[i].recurrent_states[0],r) and torch.equal(full.layers[i].conv_states[0],c)
assert all(full.layers[i].keys.size(2)==n for i in ATT); print('5 decoding leaves the saved cache unchanged OK')

lo=next(i for i in items if i['task']=='locomo')
short=lo['history'][:6000]
small=[dict(items[0],history=it['history'][:9000],qs=[dict(items[0]['qs'][0],spans=[[1500,1600]])]),
       dict(lo,history=short,qs=[dict(q,spans=[[900,1000]]) for q in lo['qs'][:2]])]
CAP=4
rows=run(small,save); assert len(rows)==15
fake=[dict(r,score=dict(full=1,removed=.2,random=.2,evidence=.9,recent_text=0)[r['condition']],category='x') for r in rows]
assert all(v.startswith('RECALL HELPS') for v in verdict(fake).values())
assert (tmp/'q35.zip').exists(); shutil.rmtree(tmp); print('6 end-to-end OK')
