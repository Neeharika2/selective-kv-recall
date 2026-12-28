"""Check the exported code with a real Qwen3 tokenizer and small random Qwen3."""
import json,os,tempfile
from pathlib import Path
cells=json.loads((Path(__file__).parent/'kaggle/E44.ipynb').read_text())['cells']
def cell(i):return ''.join(cells[i]['source'])
exec(cell(1).split('if not torch.cuda')[0])
torch.set_num_threads(4)
device='cpu'
tmp=tempfile.TemporaryDirectory()
root=Path(tmp.name)/'results'
root.mkdir()
tok=AutoTokenizer.from_pretrained(os.environ['QWEN3_TOKENIZER'],local_files_only=True)
torch.manual_seed(1)
config=transformers.Qwen3Config(vocab_size=len(tok),hidden_size=64,head_dim=32,
    intermediate_size=96,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=32768)
model=AutoModelForCausalLM.from_config(config,attn_implementation='eager').eval()
for i in (3,4,5,6): exec(cell(i))
# Compare reconstructed full attention with native attention summed over each chunk.
rec=sample('original',0)
q=prepare(rec['qs'][0])
ids=encode(rec['history'])[:2560]
n=len(ids)
history=tok.decode(ids)
assert encode(history)==ids
prefix=prefill(history)
banks,off=banks_for(prefix,n)
got=rank(prefix,banks,off,n,q,full=True)
cache=DynamicCache()
for i,(k,v) in enumerate(prefix):cache.update(k,v,i)
out=model(torch.tensor([q['ids']]),past_key_values=cache,use_cache=True,output_attentions=True,logits_to_keep=1)
expected=torch.stack([x[...,S:S+C*off].reshape(-1,off,C).sum(-1).mean(0) for x in out.attentions]).mean(0)
print('Max absolute error',float((got-expected).abs().max()))
torch.testing.assert_close(got,expected,atol=1e-6,rtol=1e-5)
model.set_attn_implementation('sdpa')
scale=fit_set([custom(1,0),custom(1,1)])
rows=evaluate('original',0)+evaluate('fresh',0)
assert len(rows)==14 and len(save(rows))==14
assert all(r['covered'] for r in rows if r['method'] in ('forced','hybrid','name_field'))
print('Passed both splits and all seven conditions')
