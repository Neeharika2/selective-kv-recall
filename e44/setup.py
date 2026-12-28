import csv, json, math, os, random, re, time, shutil
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
import torch, transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

torch.set_grad_enabled(False)
if not torch.cuda.is_available():
    raise RuntimeError('Select GPU T4 x2 and start a new session.')
device='cuda:0'
root=Path('/kaggle/working/e44')
root.mkdir(exist_ok=True,parents=True)
paths=[]
for path in Path('/kaggle/input').rglob('config.json'):
    cfg=json.loads(path.read_text())
    if (cfg.get('model_type'),cfg.get('hidden_size'),cfg.get('num_hidden_layers'))==('qwen3',2560,36):
        paths.append(path.parent)
assert len(paths)==1, f'Attach just one Qwen3-4B model. Matching paths: {paths}'
model_dir=paths[0]
tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,
    dtype=torch.float16,attn_implementation='sdpa').eval().to(device)
assert model.config.model_type=='qwen3'
assert model.config.num_key_value_heads==8 and model.config.head_dim==128
print(torch.cuda.get_device_name(0),torch.__version__,transformers.__version__,model_dir)
print('Allocated after load (MiB)',round(torch.cuda.memory_allocated()/2**20))
