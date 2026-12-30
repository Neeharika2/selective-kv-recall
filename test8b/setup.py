import copy,csv,json,os,random,re,shutil,sys,time
from collections import Counter
from pathlib import Path
from statistics import mean
import torch,transformers
from transformers import AutoTokenizer,AutoModelForCausalLM,DynamicCache,Qwen3_5ForCausalLM
torch.set_grad_enabled(False); device='cuda:0'
KIND=sys.argv[1]; root=Path('/kaggle/working/test8b'); root.mkdir(parents=True,exist_ok=True)
NAME,REVISION=dict(qwen35=('Qwen/Qwen3.5-4B','851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'),qwen25=('Qwen/Qwen2.5-3B-Instruct','aa8e72537993ba99e69dfaafa59ed015b17504d1'))[KIND]
tok=AutoTokenizer.from_pretrained(NAME,revision=REVISION)
model=(Qwen3_5ForCausalLM if KIND=='qwen35' else AutoModelForCausalLM).from_pretrained(NAME,revision=REVISION,dtype=torch.float16,attn_implementation='sdpa').eval().to(device); text_config=model.config
def finite(): return bool(torch.isfinite(model(input_ids=torch.tensor([tok.encode('The two friends met again in the park. '*300)],device=device),logits_to_keep=1).logits).all())
if not finite():
    model=model.to(torch.bfloat16); print(KIND,'uses bfloat16 because float16 overflows',flush=True); assert finite()
suffix=tok.apply_chat_template([{'role':'user','content':'Q35_USER'}],tokenize=False,add_generation_prompt=True,enable_thinking=False).split('Q35_USER',1)[1]
print(KIND,NAME,torch.cuda.get_device_name(0),model.dtype,flush=True)
