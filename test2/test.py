"""CPU checks with tiny random weights. Confirms the cache surgery is exact. No benchmark scores."""
import copy,csv,json,os,random,re,shutil,sys,tempfile,time
from collections import Counter
from pathlib import Path
from statistics import mean
import torch,transformers
from transformers import AutoTokenizer,DynamicCache,Qwen3_5Config,Qwen3_5ForCausalLM,Qwen3_5ForConditionalGeneration
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'q35'))
from data import locomo,synthetic
torch.set_grad_enabled(False); torch.manual_seed(0); torch.set_num_threads(4)
here=Path(__file__).resolve().parents[1]/'q35'; device='cpu'; REVISION='test'
tmp=Path(tempfile.mkdtemp()); root=tmp/'test2'; root.mkdir()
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
exec((Path(__file__).resolve().parent/'study.py').read_text())
items=synthetic()+locomo(); it=items[0]
ids,off,s,m=layout(it['history'][:9000]); n=len(ids); full=prefill(ids); banks=build_banks(full,s,m)
prompt,sets=token_sets('Question: What is the badge color?'+suffix,'What is the badge color?')
assert tok.decode([prompt[i] for i in sets['question']]).strip()=='What is the badge color?'
scores=rank_all(full,banks,prompt,sets,s,m,n)

# Oracle shares must equal the model's real attention weights.
model.set_attn_implementation('eager')
w=model(input_ids=torch.tensor([prompt]),past_key_values=view(full),position_ids=torch.arange(n,n+len(prompt))[None],use_cache=True,output_attentions=True).attentions
w=[a for a in w if a is not None and a.dim()==4 and a.shape[-1]==n+len(prompt)]; assert len(w)==len(ATT)
real=torch.stack([a[0,:,:,s:s+m*C].unflatten(-1,(m,C)).sum(-1).mean(0) for a in w]).mean(0)
for kind,t in sets.items(): assert torch.allclose(real[t].mean(0),scores['oracle',kind],atol=1e-5)
model.set_attn_implementation('sdpa'); print('1 oracle equals real attention OK')

# With identical keys inside each chunk, labels must match exact keys.
same=[dict(b,exact=b['mean'].expand(-1,-1,C,-1)) for b in banks]
for b in same: b['mean'],b['labels']=make_labels(b['exact'])
z=rank_all(full,same,prompt,sets,s,m,n)
for x in ('mean','labels'): assert torch.allclose(z[x,'question'],z['exact','question'],atol=1e-6)
assert not torch.allclose(scores['labels','question'],scores['exact','question'],atol=1e-7); print('2 label arithmetic OK')

lo=next(i for i in items if i['task']=='locomo'); ids,off,s,m=layout(lo['history'])
for j in (0,40,m-1):
    t=sorted(date_tokens([j],lo['dates'],off,s)); line=tok.decode([ids[i] for i in t])
    assert re.search(r'20\d\d',line) and t[0]<=s+j*C+C; print('  chunk',j,'date',repr(line))
print('3 session dates OK')

hits=Counter()
for x in items[:50]:
    ids,off,s,m=layout(x['history']); q=x['qs'][0]
    hits[set(evidence_chunks(q['spans'],off,s,m))<=set(bm25(tok.batch_decode([ids[s+j*C:s+(j+1)*C] for j in range(m)]),q['question']))]+=1
print('4 text search on synthetic, records fully found:',hits[True],'of 50')

CAP=4
small=[dict(it,history=it['history'][:9000],qs=[dict(it['qs'][0],spans=[[1500,1600]])]),
       dict(lo,history=lo['history'][:9000],dates=[d for d in lo['dates'] if d[1]<9000],qs=[dict(q,spans=[[900,1000]]) for q in lo['qs'][:2]])]
earlier={q['id']:{c:dict(answer='a',score=0.0,chunks=[],visible_kv_mib=1) for c in ('full','removed','random','evidence')} for i in small for q in i['qs']}
rows,ranks=run2(small,earlier,save2)
assert len(rows)==3*(len(REUSED)+len(DECODE))+2*len(DATED) and drift(rows,earlier)['n']==3
val=dict(full=1,evidence=1,labels=.8,removed=0,random=0,recent=0)
fake=[dict(r,score=val.get(r['condition'],.5),category='x') for r in rows]
assert all(v['labels']=='PASS' for v in verdict2(fake,ranks).values())
assert (tmp/'test2.zip').exists() and token_table(rows,ranks); shutil.rmtree(tmp); print('5 end-to-end OK')
