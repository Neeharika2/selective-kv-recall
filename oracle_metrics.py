"""Compute full-attention diagnostics separately after collecting label predictions."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from recall.recall import C, S, K, locomo, synthetic, pairs, decode

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("report")
    p.add_argument("--model",required=True)
    p.add_argument("--locomo")
    p.add_argument("--dev",type=int,default=0,choices=range(3))
    args = p.parse_args()
    torch.set_num_threads(4)
    report = json.loads(Path(args.report).read_text())
    tok = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
             attn_implementation="sdpa",torch_dtype=torch.float32).eval()
    def encode(s):
        return tok(s,add_special_tokens=False,return_tensors="pt").input_ids
    history, questions = locomo(args.locomo,args.dev) if args.locomo else synthetic()
    ids = encode(history)
    n, off = report["n"], report["off"]
    assert ids.size(1)==n and off>=K
    cache = DynamicCache()
    for block in ids.split(256,dim=1):
        model.model(block,past_key_values=cache,use_cache=True)
    for row, (question, gold) in zip(report["rows"],questions):
        assert row["question"]==question and row["gold"]==gold
        q = encode(question+"<|im_end|>\n<|im_start|>assistant\n")
        full = DynamicCache()
        for i, layer in enumerate(pairs(cache)):
            full.update(*layer,i)
        model.set_attn_implementation("eager")
        out = model(q, past_key_values=full, use_cache=True, output_attentions=True, logits_to_keep=1)
        weights = torch.stack([a.mean((0,1,2)) for a in out.attentions]).mean(0)
        assert abs(weights.sum().item()-1)<1e-4
        mass = weights[S:S+C*off].reshape(off,C).sum(1)
        model.set_attn_implementation("sdpa")
        row.update(true_mu=mass.sum().item(),mass4=(mass[row["top"]].sum()/mass.sum()).item(),
                   recent4=(mass[-K:].sum()/mass.sum()).item(),
                   oracle4=(mass.topk(K).values.sum()/mass.sum()).item(),
                   full=decode(model,tok,out,n+q.size(1),32 if args.locomo else 6))
        del out, full
        print(row["mass4"],row["true_mu"],flush=True)
    Path(args.report).with_suffix(".oracle.json").write_text(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
