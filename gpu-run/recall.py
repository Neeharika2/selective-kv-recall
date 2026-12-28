"""Single-history Qwen2.5 recall experiment. Prefix positions are never renumbered."""
import argparse
import sys
import json
import math
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

C, W, S, K = 64, 256, 4, 4


def labels(keys):
    # [kv_heads, chunks, tokens, dim] -> mean + three largest-norm keys
    ids = keys.float().norm(dim=-1).argsort(dim=-1, descending=True, stable=True)[..., :3]
    landmarks = keys.gather(-2, ids[..., None].expand(*ids.shape, keys.size(-1)))
    return torch.cat([keys.float().mean(-2, keepdim=True).to(keys.dtype), landmarks], -2)


def shares(q, visible, summary, log_scale=0.0):
    """Inputs grouped by KV head. Visible includes the message, masked causally."""
    h, groups, m, d = q.shape
    count, width = summary.shape[1:3]
    q = q.float().reshape(h, groups*m, d) / math.sqrt(d)
    resident = (q @ visible.float().transpose(-1, -2)).view(h, groups, m, -1)
    future = torch.ones(m, m, device=q.device, dtype=torch.bool).triu(1)
    resident[..., -m:].masked_fill_(future, -torch.inf)
    denom = resident.logsumexp(-1, keepdim=True)
    logits = q @ summary.float().flatten(1, 2).transpose(-1, -2)
    chunks = logits.view(h, groups, m, count, width).logsumexp(-1) + math.log(C/width) + log_scale
    total = torch.logaddexp(denom, chunks.logsumexp(-1, keepdim=True))
    return (chunks-total).exp().mean((0, 1, 2))


def pairs(cache):
    return [(layer.keys, layer.values) for layer in cache.layers]


class Store:
    def __init__(self, prefix):
        key = prefix[0][0]
        _, h, self.n, d = key.shape
        self.scale = None
        self.device = key.device
        self.cuda = key.is_cuda
        self.chunks = max(0, (self.n-S-W)//C)
        budget = max(2048, self.n//10)
        available = budget - 2*self.chunks - (self.n-self.chunks*C) - 8*C
        self.off = max(0, self.chunks - max(0, available//C))
        self.host = torch.empty((self.off, len(prefix), 2, h, C, d),
                                dtype=key.dtype, pin_memory=self.cuda)
        self.resident, self.summary = [], []
        for i, (keys, values) in enumerate(prefix):
            blocks = keys[0, :, S:S+self.chunks*C].reshape(h, self.chunks, C, d)
            self.summary.append(labels(blocks))
            compact = []
            for j, tensor in enumerate((keys, values)):
                end = S+self.off*C
                old = tensor[0, :, S:end].reshape(h, self.off, C, d).transpose(0, 1)
                self.host[:, i, j].copy_(old, non_blocking=self.cuda)
                compact.append(torch.cat((tensor[:, :, :S], tensor[:, :, end:]), dim=2))
            self.resident.append(compact)
        self.sync()
        self.chunk_bytes = len(prefix)*2*h*C*d*key.element_size()

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def restore(self, selected):
        if len(set(selected)) != len(selected) or any(i < 0 or i >= self.off for i in selected):
            raise ValueError("Invalid chunk ids")
        cache = DynamicCache()
        elapsed = None
        if selected:
            batch = torch.empty((len(selected), *self.host.shape[1:]), dtype=self.host.dtype,
                                pin_memory=self.cuda)
            torch.index_select(self.host, 0, torch.tensor(sorted(selected)), out=batch)
            if self.cuda:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                batch = batch.to(self.device, non_blocking=True)
                end.record()
                end.synchronize()
                elapsed = start.elapsed_time(end)
        for i, layer in enumerate(self.resident):
            if selected:
                parts = []
                for j, t in enumerate(layer):
                    old = batch[:, i, j].transpose(0, 1).flatten(1, 2).unsqueeze(0)
                    parts.append(torch.cat([t[:, :, :S], old, t[:, :, S:]], 2))
                layer = parts
            cache.update(*layer, i)
        return cache, elapsed


def calibration_totals(q, old, summary):
    """Log sums over all message tokens, grouped query heads and removed keys."""
    h, _, _, d = q.shape
    q = q.float().flatten(1, 2) / math.sqrt(d)
    def total(x):
        logits = q @ x.flatten(1, 2).float().transpose(1, 2)
        return logits.logsumexp((1, 2))
    return torch.stack([total(old), total(summary) + math.log(C/summary.size(2))])


def probe(model, store, query, fit=None):
    past, _ = store.restore([])
    pos = torch.arange(store.n, store.n+query.size(1), device=query.device)[None]
    cos, sin = model.model.rotary_emb(store.resident[0][0], pos)
    raw = []
    handles = [layer.self_attn.q_proj.register_forward_hook(lambda mod, args, out: raw.append(out))
               for layer in model.model.layers]
    try:
        result = model(query, past_key_values=past, position_ids=pos, use_cache=True, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    rankings = []
    for i, (x, (key, _), summary) in enumerate(zip(raw, pairs(past), store.summary, strict=True)):
        _, h, _, d = key.shape
        x = x.view(1, query.size(1), -1, d).transpose(1, 2)
        a, b = x.chunk(2, -1)
        q = x*cos[:, None] + torch.cat((-b, a), -1)*sin[:, None]
        q = q.reshape(h, -1, query.size(1), d)
        summary = summary[:, :store.off]
        if fit is not None:
            # Calibration only. Production ranking never reads host keys.
            old = store.host[:, i, 0].transpose(0, 1).to(q.device)
            fit.append(calibration_totals(q, old, summary))
        scale = store.scale[i, :, None, None, None] if store.scale is not None else 0.
        rankings.append(shares(q, key[0], summary, scale))
    return torch.stack(rankings).mean(0), result


def decode(model, tok, result, pos, limit):
    tokens = []
    for i in range(limit):
        token = result.logits[:, -1].argmax(-1, keepdim=True)
        if token.item() in tok.all_special_ids:
            break
        tokens.append(token.item())
        if i+1 < limit:
            result = model(token, past_key_values=result.past_key_values, use_cache=True,
                           position_ids=torch.tensor([[pos+i]], device=token.device), logits_to_keep=1)
    return tok.decode(tokens).strip().lower().rstrip(".")


def run_question(model, tok, store, q, tau, limit, compare):
    store.sync()
    start = time.perf_counter()
    ranks, state = probe(model, store, q)
    mu = ranks.sum().item()
    top = ranks.argsort(descending=True, stable=True)[:K].tolist()
    trigger = bool(top) and mu >= tau
    endpos = store.n + q.size(1)

    def recall():
        past, ms = store.restore(top)
        pos = torch.arange(store.n, endpos, device=q.device)[None]
        return model(q, past_key_values=past, position_ids=pos, use_cache=True, logits_to_keep=1), ms

    transfer = None
    if trigger:
        del state
        state, transfer = recall()
    store.sync()
    prefill_ms = (time.perf_counter()-start)*1000
    pred = decode(model, tok, state, endpos, limit)
    del state
    row = dict(mu=mu, top=top, triggered=trigger, gated=pred, prefill_ms=prefill_ms,
               h2d_ms=transfer, h2d_bytes=len(top)*store.chunk_bytes if store.cuda and trigger else 0)
    # Counterfactual comparisons are outside the measured gated path.
    if compare:
        row["never"] = decode(model, tok, probe(model, store, q)[1], endpos, limit) if trigger else pred
        if trigger:
            row["always"] = pred
            row["always_h2d_ms"] = transfer
        else:
            comparison, row["always_h2d_ms"] = recall()
            row["always"] = decode(model, tok, comparison, endpos, limit)
        row["always_h2d_bytes"] = len(top)*store.chunk_bytes if store.cuda else 0
    return row


def synthetic():
    names = "Ada Ben Cal Dan Eli Fay Gus Hal Ivy Jan".split()
    colors = "red blue green yellow purple orange black white pink brown".split()
    history = "<|im_start|>system\nAnswer with the exact color only.<|im_end|>\n<|im_start|>user\nRecords:\n"
    for i in range(320):
        if i < 200 and i % 20 == 0:
            history += f"{names[i//20]}'s secret color is {colors[i//20]}.\n"
        history += f"Log entry {i}: The library opens in the morning and closes at sunset.\n"
    return history, [(f"What is {name}'s secret color? Reply with one word.", color)
                     for name, color in zip(names, colors)]


def locomo(path, index, calibration=False):
    data = json.loads(Path(path).read_text())
    order = list(range(10))
    random.Random(0).shuffle(order)
    sample = data[order[index if calibration else 2+index]]
    conv = sample["conversation"]
    history = "<|im_start|>system\nAnswer briefly using only the conversation.<|im_end|>\n<|im_start|>user\n"
    i = 1
    while f"session_{i}" in conv:
        history += conv[f"session_{i}_date_time"]+"\n"
        for turn in conv[f"session_{i}"]:
            history += turn["speaker"]+": "+turn["text"]+"\n"
        i += 1
    qs = [(r["question"], str(r["answer"])) for r in sample["qa"] if "answer" in r]
    random.Random(0).shuffle(qs)
    return history, qs


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--locomo")
    p.add_argument("--dev", type=int, choices=range(3), default=0)
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--tau", type=float, default=0.20)
    p.add_argument("--out", default="recall.json")
    p.add_argument("--gate-only", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--fit", help="write log scales using a reserved LoCoMo calibration conversation")
    group.add_argument("--scale", help="read previously fitted log scales")
    args = p.parse_args([] if "ipykernel" in sys.modules else None)
    if args.fit and (not args.locomo or args.dev > 1):
        p.error("--fit requires --locomo and calibration index 0 or 1")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device", device, flush=True)
    if device != "cuda":
        raise RuntimeError("GPU run requires CUDA")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    path = args.model or str(next(Path("/kaggle/input").rglob("config.json")).parent)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, attn_implementation="sdpa",
        torch_dtype=torch.float16 if device=="cuda" else torch.float32).to(device).eval()
    assert model.config.model_type == "qwen2"
    def encode(s):
        return tok(s, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    history, qs = locomo(args.locomo, args.dev, bool(args.fit)) if args.locomo else synthetic()
    ids = encode(history)
    assert ids.size(1)+512 < model.config.max_position_embeddings
    cache = DynamicCache()
    for block in ids.split(256, dim=1):
        model.model(block, past_key_values=cache, use_cache=True)
    before = torch.cuda.memory_allocated() if device=="cuda" else None
    if device == "cuda":
        torch.cuda.synchronize()
        offload_start = time.perf_counter()
    store = Store(pairs(cache))
    del cache
    store.sync()
    compact_ms = (time.perf_counter()-offload_start)*1000 if device=="cuda" else None
    after = torch.cuda.memory_allocated() if device=="cuda" else None
    if args.fit:
        assert store.off > 0
        totals = []
        for question, _ in qs[:args.count]:
            fit = []
            probe(model, store, encode(question+"<|im_end|>\n<|im_start|>assistant\n"), fit)
            totals.append(torch.stack(fit, dim=1))
        exact, estimated = torch.stack(totals).logsumexp(0)
        Path(args.fit).write_text(json.dumps((exact-estimated).tolist(),allow_nan=False))
        return
    if args.scale:
        store.scale = torch.tensor(json.loads(Path(args.scale).read_text()), device=device)
        assert store.scale.shape == (len(store.resident),store.host.size(3))
    report = dict(offload_and_compact_ms=compact_ms, gpu=torch.cuda.get_device_name() if device=="cuda" else None,
                  scale=args.scale, dev=args.dev, device=device, n=store.n, off=store.off, tau=args.tau, chunk_bytes=store.chunk_bytes,
                  allocated_before=before, allocated_after=after, host_bytes=store.host.nbytes,
                  label_bytes=sum(x.nbytes for x in store.summary), rows=[])
    print(report, flush=True)
    for question, gold in qs[:args.count]:
        q = encode(question+"<|im_end|>\n<|im_start|>assistant\n")
        if device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        row = run_question(model, tok, store, q, args.tau, 32 if args.locomo else 6, not args.gate_only)
        if device=="cuda":
            row["peak_including_comparisons"] = torch.cuda.max_memory_allocated()
        row.update(question=question, gold=gold)
        print(row, flush=True)
        report["rows"].append(row)
        Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
