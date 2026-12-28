"""Offline diagnostic on a Kaggle-mounted model."""
import os, json, random
from pathlib import Path
from importlib.metadata import version
os.environ["HF_HUB_OFFLINE"]="1"
print("Transformers", version("transformers"), flush=True)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
torch.set_grad_enabled(False)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device, flush=True)
model_id = "Qwen/Qwen2.5-0.5B-Instruct"
path = str(next(Path("/kaggle/input").rglob("config.json")).parent)
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, attn_implementation="eager",
    torch_dtype=torch.float16 if device=="cuda" else torch.float32).to(device).eval()
def encode(s):
    return tok(s, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
C, W, sinks, k = 64, 256, 4, 4
names = "Ada Ben Cal Dan Eli Fay Gus Hal Ivy Jan".split()
colors = "red blue green yellow purple orange black white pink brown".split()
history = "<|im_start|>system\nAnswer with the exact color only.<|im_end|>\n<|im_start|>user\nRecords:\n"
evidence = []
for i in range(320):
    if i < 200 and i % 20 == 0:
        j = i//20
        evidence.append((encode(history).size(1)-sinks)//C)
        history += f"{names[j]}'s secret color is {colors[j]}.\n"
    history += f"Log entry {i}: The library opens in the morning and closes at sunset.\n"
ids = encode(history)
n = ids.size(1)
chunks = (n-sinks-W)//C
budget = max(2048,n//10)
resident = (budget - 2*chunks - (n-chunks*C) - 8*C)//C
off = chunks-resident
assert resident >= 0 and off > max(evidence)
print(n, chunks, off, evidence, flush=True)
cache = DynamicCache()
for block in ids.split(256,dim=1):
    model.model(block, past_key_values=cache, use_cache=True)
prefix = ([(layer.keys, layer.values) for layer in cache.layers]
          if hasattr(cache,"layers") else cache.to_legacy_cache())
def answer(query, selected, trace=False):
    keep = torch.ones(n, dtype=torch.bool, device=device)
    keep[sinks:sinks+off*C] = False
    for j in selected:
        keep[sinks+j*C:sinks+(j+1)*C] = True
    idx = keep.nonzero().flatten()
    past = DynamicCache()
    for layer, (keys, values) in enumerate(prefix):
        past.update(keys.index_select(2,idx), values.index_select(2,idx), layer)
    generated = []
    pos = n
    scores = None
    for step in range(6):
        out = model(query, past_key_values=past, use_cache=True, output_attentions=trace and step==0,
                    position_ids=torch.arange(pos,pos+query.size(1),device=device)[None,:])
        if trace and step==0:
            weights = torch.stack([a.float().mean((0,1,2)) for a in out.attentions]).mean(0)
            assert abs(weights.sum().item()-1)<0.002
            scores = weights[sinks:sinks+off*C].reshape(off,C).sum(1)
        pos += query.size(1)
        query = out.logits[:,-1].argmax(-1,keepdim=True)
        if query.item() in tok.all_special_ids:
            break
        generated.append(query.item())
    return tok.decode(generated).strip().lower().rstrip("."), scores
rows = []
for i,name in enumerate(names):
    q = encode(f"What is {name}'s secret color? Reply with one word.<|im_end|>\n<|im_start|>assistant\n")
    full, scores = answer(q,range(off),True)
    top = scores.topk(k).indices.tolist()
    preds = {"full":full}
    for tag, chosen in {"never":[], "random":random.Random(i).sample(range(off),k),
                        "recent":range(off-k,off),"oracle":top,"evidence":[evidence[i]]}.items():
        preds[tag] = answer(q, chosen)[0]
    row = dict(name=name, gold=colors[i], predictions=preds, top=top, evidence=evidence[i],
               missing=scores.sum().item(), mass4=(scores[top].sum()/scores.sum()).item())
    print(row,flush=True)
    rows.append(row)
    with open("pilot.json","w") as f:
        json.dump(dict(model=model_id,n=n,offloaded=off,rows=rows),f,indent=2)
print({tag:sum(r["predictions"][tag]==r["gold"] for r in rows) for tag in preds})
