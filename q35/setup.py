import copy,csv,json,os,random,re,shutil,time
from collections import Counter
from pathlib import Path
from statistics import mean
import torch,transformers
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer,DynamicCache,Qwen3_5ForCausalLM

torch.set_grad_enabled(False)
if not torch.cuda.is_available(): raise RuntimeError('Select GPU T4 x2 and start a new session.')
device='cuda:0'
root=Path('/kaggle/working/q35'); root.mkdir(parents=True,exist_ok=True)
REVISION='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
model_dir=snapshot_download('Qwen/Qwen3.5-4B',revision=REVISION,local_dir='/tmp/qwen35',
    allow_patterns=['*.json','*.safetensors','*.jinja'])
tok=AutoTokenizer.from_pretrained(model_dir)
model,info=Qwen3_5ForCausalLM.from_pretrained(model_dir,dtype=torch.float16,attn_implementation='sdpa',output_loading_info=True)
assert not info['missing_keys'],info['missing_keys']
model=model.eval().to(device); text_config=model.config
print(torch.cuda.get_device_name(0),torch.__version__,transformers.__version__)
print('Allocated MiB',round(torch.cuda.memory_allocated()/2**20))
