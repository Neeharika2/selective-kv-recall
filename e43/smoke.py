"""Exercise all arms on the first two examples with a tiny random model, no benchmark scores."""
import json,os,tempfile
from pathlib import Path
tmp=tempfile.TemporaryDirectory()
os.environ['E43_OUT']=tmp.name+'/test'
cells=json.loads((Path(__file__).parent/'kaggle/E43.ipynb').read_text())['cells']
src=''.join(cells[2]['source'])
exec(src[:src.index('model = AutoModel')]+"""
config=transformers.Qwen2Config(vocab_size=len(tok),hidden_size=64,intermediate_size=128,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=32768)
model=AutoModelForCausalLM.from_config(config).eval().to(device)
"""+src[src.index("assert model.config"):])
for i in (3,4,5,6): exec(''.join(cells[i]['source']))
scale=scale[:,:1]
rows=evaluate('original',0)+evaluate('fresh',0)
assert len(rows)==14
assert all(r['covered'] for r in rows if r['method'] in ('forced','hybrid','name_field'))
assert len(save(rows))==14
print('Passed both splits and all conditions with tiny random weights')
