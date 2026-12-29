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
tmp=Path(tempfile.mkdtemp()); root=tmp/'test4'; root.mkdir()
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
import math,nbformat
from statistics import median
base=Path(__file__).resolve().parents[1]
# Run the exact code cells that ship in the notebook.
cells=[c.source for c in nbformat.read(base/'test4/kaggle/Test4.ipynb',4).cells if c.cell_type=='code']
exec(cells[3]); exec(cells[4]); exec(cells[5])
made=next(i for i in items) if 'items' in globals() else None
it=synthetic(1)[0]; ids,off,s,m=layout(it['history'][:9000]); n=len(ids); full=prefill(ids); store=Offloaded(full,s,m,n)
prompt=encode('What is the badge color?'+suffix)
for chunks in ([0],[1,4,6],[0,2,5,m-1]):
    a=view(full,positions(chunks,s,m,n)); b,_,_=store.recall(store.base(),chunks)
    for i in ATT: assert torch.equal(a.layers[i].keys,b.layers[i].keys) and torch.equal(a.layers[i].values,b.layers[i].values)
    for i in LIN: assert torch.equal(a.layers[i].recurrent_states[0],b.layers[i].recurrent_states[0])
    assert decode(a,prompt,n,5)[0]==answer(b,prompt,n,5,tick())['answer']
print('1 KV restored from CPU is identical OK')
kept=[store.kept.layers[i].keys.clone() for i in ATT]; one('kv',store,ids,s,m,n,[1,2],prompt,4); one('rag_chat',store,ids,s,m,n,[1,2],prompt,4)
assert all(torch.equal(store.kept.layers[i].keys,k) for i,k in zip(ATT,kept)); print('2 questions do not affect each other OK')
text=tok.decode(pasted([1,3],ids,s)); assert text.startswith(INTRO) and text.count('[...]')==1 and tok.decode(ids[s+3*C:s+4*C]) in text
r=one('rag_new',store,ids,s,m,n,[1,3],prompt,4); assert r['read_tokens']<s+2*C+C+W+60+len(prompt) and r['first_token_ms']<=r['total_ms']; print('3 RAG prompt OK')
CAP=4; lo=locomo()[0]
small=[dict(it,history=it['history'][:9000],qs=[dict(it['qs'][0],spans=[[1500,1600]])]),dict(lo,history=lo['history'][:9000],qs=[dict(q,spans=[[900,1000]]) for q in lo['qs'][:2]])]
earlier={q['id']:{c:dict(answer='a',score=0.0,chunks=[1]) for c in COPIED} for i in small for q in i['qs']}
rows,memory=run4(small,earlier,save4); assert len(rows)==3*(2+6)+3 and len(memory)==2
def fake(v,ms): return [dict(r,category='x',score=v.get(r['condition'],.3),first_token_ms=ms.get(r['condition'],100)) for r in rows]
assert 'ACCURATE' in verdict4(fake(dict(kv_search=.9),{}))['decision'] and 'FASTER' in verdict4(fake({},dict(kv_search=50)))['decision'] and 'NO CLEAR' in verdict4(fake({},{}))['decision']
assert (tmp/'test4.zip').exists(); shutil.rmtree(tmp); print('4 end-to-end and decision rule OK')
