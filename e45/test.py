"""Check the exported code with a real Qwen3 tokenizer and small random Qwen3."""
import zipfile
import json,os,tempfile
from pathlib import Path
cells=json.loads((Path(__file__).parent/'kaggle/E45.ipynb').read_text())['cells']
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
model.set_attn_implementation('sdpa')
for i in (3,4,5,6):exec(cell(i))
for split in ('original','fresh'):
    for i in range(50):
        rec,q,ref,stop,g=plan(split,i)
        assert stop==17
        assert set(g['name_field','pinned'])-set(g['name_field','baseline'])==set(range(4,17))
        for m in ['name_field','hybrid']:
            seq=g[m,'baseline']
            assert seq==[pos for c in ref[m]['chunks'] for pos in range(S+C*c,S+C*(c+1))]
print('All 100 histories and 400 cache selections verified')
rows=evaluate('original',0)+evaluate('fresh',3)
assert len(rows)==8 and len(save(rows))==6
assert all(r['same_tokens'] for r in paired(rows) if r['method']=='hybrid')
assert zipfile.is_zipfile(root.parent/'e45-results.zip')
print('Both splits, identical controls and ZIP output passed with tiny Qwen3 weights')
