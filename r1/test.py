"""CPU check with tiny random weights. Confirms scoring, cache reuse and data. No benchmark scores."""
import os,csv,json,random,shutil,tempfile
from collections import Counter
from pathlib import Path
from statistics import mean
import torch,transformers
from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM,DynamicCache
from data import load
torch.set_grad_enabled(False); torch.manual_seed(0)
device='cpu'; root=Path(tempfile.mkdtemp())/'r1'; root.mkdir()
tok=AutoTokenizer.from_pretrained(os.environ['QWEN3_TOKENIZER'],local_files_only=True)
model=Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok),hidden_size=32,intermediate_size=64,num_hidden_layers=2,
    num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=40960)).eval()
here=Path(__file__).resolve().parent
exec(next(s for s in (here/'build.py').read_text().split('"""') if s.startswith('marker=')))
exec((here/'study.py').read_text())
assert score('Unknown.','unknown',5)==1 and score('A red car','unknown',5)==0
assert score('10 May 2023','10 May, 2023',2)==1 and score('the dancing','dance',4)==1
assert score('hiking, chess','chess, hiking',1)==1 and score('No','No; because x',3)==1 and score('blue','red',4)==0
convs=load()
qs=[q for c in convs for q in c['qs']]
print('questions',len(qs),'with evidence',sum(bool(q['evidence']) for q in qs))
for c in convs:  # one continuous template, identical tokens when split
    q=c['qs'][0]['question']; sys_text=c['header'].split('system\n',1)[1].split('<|im_end|>')[0]
    whole=tok.apply_chat_template([dict(role='system',content=sys_text),dict(role='user',content=c['history'][len(c['header']):]+q)],
        tokenize=False,add_generation_prompt=True,enable_thinking=False)
    assert encode(whole)==encode(c['history'])+encode(q+suffix)
CAP=6
small=[dict(c,history=c['history'][:4000],qs=c['qs'][:3]) for c in convs[:2]]
rows=run(small,save)
# Reused, cropped cache must match a fresh cache.
for r in rows:
    if r['context']!='full': continue
    c=next(c for c in small if c['id']==r['conv'])
    fresh,n=prefill(c['history'])
    assert answer(fresh,n,PROMPTS[r['prompt']].format(r['question']))[0]==r['answer']
assert len(summarize(rows))>4 and set(decision(rows))>={'usable','low95'}
assert (root.parent/'r1.zip').exists()
shutil.rmtree(root.parent)
print('OK',len(rows),'responses')
