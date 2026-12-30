# Topic embeddings for EpiCache are made first, so that this model is gone before the large ones load.
import json,torch,numpy as np,torch.nn.functional as F
from transformers import AutoModel,AutoTokenizer
torch.set_grad_enabled(False); items,novel=json.load(open('data.json'))
if torch.cuda.device_count()<2: raise RuntimeError('Select GPU T4 x2 and start a new session.')
etok=AutoTokenizer.from_pretrained('Qwen/Qwen3-Embedding-0.6B',padding_side='left',revision='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3')
emodel=AutoModel.from_pretrained('Qwen/Qwen3-Embedding-0.6B',dtype=torch.float32,revision='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3').eval().cuda()
texts=[]
for it in items:
    for i in range(0,len(it['turns']),4):
        texts.append('Task: Analyze conversation content to identify main topics and themes\nQuery: What are the main topics and themes discussed in this conversation?\n\nDocument: '+''.join(f'{a} said, "{b}"\n' for a,b in it['turns'][i:i+4]))
    texts+=['\nQuery:'+q['question'] for q in it['qs']]
out=[]
for i in range(0,len(texts),16):
    b=etok(texts[i:i+16],padding=True,truncation=True,max_length=2048,return_tensors='pt').to('cuda'); out.append(F.normalize(emodel(**b).last_hidden_state[:,-1],dim=-1).cpu())
np.save('vectors.npy',torch.cat(out).numpy()); json.dump(texts,open('texts.json','w')); print('Topic embeddings ready:',len(texts))
