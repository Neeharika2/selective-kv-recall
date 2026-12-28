def rank(prefix,banks,off,n,item,full=False,scale=None):
    # Capture normalized queries before RoPE. Cached keys already include normalization and RoPE.
    end=S+off*C
    past=DynamicCache()
    for i,(k,v) in enumerate(prefix):
        def keep(t):
            return t if full else torch.cat((t[:,:,:S],t[:,:,end:]),2)
        past.update(keep(k),keep(v),i)
    ids=torch.tensor([item['ids']],device=device)
    m=ids.size(1)
    pos=torch.arange(n,n+m,device=device)[None]
    cos,sin=model.model.rotary_emb(prefix[0][0],pos)
    raw=[]
    hooks=[layer.self_attn.q_norm.register_forward_hook(lambda mod,args,out:raw.append(out))
           for layer in model.model.layers]
    try:
        forward(ids,past,n)
    finally:
        for hook in hooks: hook.remove()
    scores=[]
    fit=[]
    for i,(x,layer,bank) in enumerate(zip(raw,past.layers,banks,strict=True)):
        k=layer.keys
        _,h,_,d=k.shape
        assert x.shape==(1,m,model.config.num_attention_heads,d)
        x=x.transpose(1,2)
        a,b=x.chunk(2,-1)
        q=(x*cos[:,None]+torch.cat((-b,a),-1)*sin[:,None]).reshape(h,-1,m,d)
        q=q.float()*model.model.layers[i].self_attn.scaling
        if full:
            vis=torch.cat((k[:,:,:S],k[:,:,end:]),2)
            mass=chunk_mass(q,bank['exact'])
        else:
            vis=k
            mass=chunk_mass(q,bank['labels'])
            if scale is None:
                exact=chunk_mass(q,bank['exact'])
                fit.append(torch.stack([t.logsumexp((1,2,3)) for t in (exact,mass)]))
                continue
            mass=mass+scale[i,:,None,None,None]
        scores.append(share(mass,denominator(q,vis[0])).mean((0,1,2)))
    if fit: return torch.stack(fit,dim=1).double()
    return torch.stack(scores).mean(0).cpu()

def fit_set(records):
    total=None
    for i,rec in enumerate(records):
        check_prompt(rec)
        prefix=prefill(rec['history'])
        n=prefix[0][0].size(2)
        banks,off=banks_for(prefix,n)
        v=rank(prefix,banks,off,n,prepare(rec['qs'][0]))
        total=v if total is None else torch.logaddexp(total,v)
        del banks,prefix
        if (i+1)%5==0: print('Calibration',i+1,'of',len(records),flush=True)
    scale=(total[0]-total[1]).float()
    assert torch.isfinite(scale).all()
    return scale
