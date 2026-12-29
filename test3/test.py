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
tmp=Path(tempfile.mkdtemp()); root=tmp/'test3'; root.mkdir()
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
base=Path(__file__).resolve().parents[1]
t2=(base/'test2/study.py').read_text(); exec(t2[:t2.index('def date_tokens(')])
import importlib.util
sp=importlib.util.spec_from_file_location('new',base/'test3/data.py'); new=importlib.util.module_from_spec(sp); sp.loader.exec_module(new)
exec((base/'test3/study.py').read_text())
made=new.spread(); place=[]; found=Counter(); size=[]
for x in made:
    ids,off,s,m=layout(x['history']); q=x['qs'][0]; ev=evidence_chunks(q['spans'],off,s,m); assert ev
    text=tok.decode([ids[t] for j in ev for t in range(s+j*C,s+j*C+C)]); assert q['gold'] in text
    place.append(ev[0]/m); size.append(len(ids))
    b=bm25(tok.batch_decode([ids[s+j*C:s+(j+1)*C] for j in range(m)]),q['question'])
    found[q['wording'],'bm25 all']+=set(ev)<=set(b); found[q['wording'],'bm25 some']+=bool(set(ev)&set(b)); found[q['wording'],'first four']+=set(ev)<=set(range(4)); found[q['wording'],'n']+=1
print('1 new data OK. Tokens',min(size),'-',max(size),'| facts per fifth of the chat',[sum(int(p*5)==i for p in place) for i in range(5)]); print('  ',dict(found))
assert len({(x['qs'][0]['question']) for x in made})>50

ids,off,s,m=layout(made[0]['history'][:9000]); n=len(ids); full=prefill(ids); banks=build_banks(full,s,m)
prompt,sets=token_sets('What is the badge color?'+suffix,'What is the badge color?')
# Making chunks visible through the bank must equal the attention shares of the real reduced cache.
pair=[2,5]; tape=probe(view(full,positions(pair,s,m,n)),prompt,n); seen=[with_chunks(b,pair) for b in banks]
for i,b in zip(ATT,seen):
    real=view(full,positions(pair,s,m,n)).layers[i].keys[0]
    assert real.size(1)==b['resident'].size(1) and torch.allclose(real.sum(1),b['resident'].sum(1),atol=1e-3)
x=chunk_scores(tape,seen,'exact',sets['question']); assert x.shape==(m,) and 0<float(x.sum())<1
flat=chunk_scores(tape,banks,'labels',sets['question']); assert torch.allclose(correct(flat,flat),torch.zeros(m),atol=1e-6)
assert not set(best(x,2,pair))&set(pair); print('2 two-step and correction OK')

CAP=4; lo=next(i for i in locomo() if i['id'])
small=[dict(y,history=y['history'][:9000],qs=[dict(y['qs'][0],spans=[[1500,1600]])]) for y in (made[0],made[2])]
small+=[dict(lo,history=lo['history'][:9000],qs=[dict(q,spans=[[900,1000]]) for q in lo['qs'][:2]])]
earlier={q['id']:{c:dict(answer='a',score=0.0,chunks=[1],visible_kv_mib=1) for c in COPIED+['bm25']} for q in small[2]['qs']}
rows,ranks=run3(small,earlier,save3)
assert len(rows)==2*len(SYNTH)+2*(len(COPIED)+len(NEW)) and drift3(rows,earlier)['n']==2
assert all(len(r['chunks'])==K for r in ranks)
fake=lambda v:[dict(r,score=v.get(r['condition'],.4),category='x') for r in rows]
assert verdict3(fake(dict(two_step=.9)))['decision']=='USE two_step' and verdict3(fake({}))['decision'].startswith('USE TEXT')
assert (tmp/'test3.zip').exists(); shutil.rmtree(tmp); print('3 end-to-end and decision rule OK')
