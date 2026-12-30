from transformers import AutoModel
import torch.nn.functional as F
spot='cuda:1' if torch.cuda.device_count()>1 else 'cuda:0'
etok=AutoTokenizer.from_pretrained('Qwen/Qwen3-Embedding-0.6B',padding_side='left')
emodel=AutoModel.from_pretrained('Qwen/Qwen3-Embedding-0.6B',dtype=torch.float32).eval().to(spot)
def embed(texts):
    """Last-token embedding, as in the EpiCache code."""
    out=[]
    for i in range(0,len(texts),16):
        b=etok(texts[i:i+16],padding=True,truncation=True,max_length=2048,return_tensors='pt').to(spot)
        out.append(F.normalize(emodel(**b).last_hidden_state[:,-1],dim=-1).cpu())
    return torch.cat(out).numpy()
print('Search model for EpiCache on',spot,embed(['hello']).shape)
