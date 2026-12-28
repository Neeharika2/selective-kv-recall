"""Exercise all arms on the first history with a tiny random model, no benchmark scores."""
import json,os,tempfile
from pathlib import Path
tmp=tempfile.TemporaryDirectory()
os.environ['E42_OUT']=tmp.name+'/test'
cells=json.loads((Path(__file__).parent/'kaggle/E42.ipynb').read_text())['cells']
src=''.join(cells[2]['source'])
exec(src[:src.index('model = AutoModel')]+"""
config=transformers.Qwen2Config(vocab_size=len(tok),hidden_size=64,intermediate_size=128,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=32768)
model=AutoModelForCausalLM.from_config(config).eval().to(device)
"""+src[src.index("assert model.config"):])
for i in (3,4,5):exec(''.join(cells[i]['source']))
rows=evaluate_one(0)
assert len(rows)==8
summary=save(rows)
assert len(summary)==8
assert all(r['covered']==(r['method'] in ('full','forced')) for r in rows)
print('Passed all eight conditions with a tiny random model')
