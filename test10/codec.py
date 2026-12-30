D=getattr(text_config,"head_dim",None) or text_config.hidden_size//Q; MiB=2**20
# ---------- positions ----------
def turn(k,delta):
    """Move keys by `delta` positions. Turning by minus the position removes the position completely."""
    p=torch.as_tensor(delta,device=device)[None]; cos,sin=model.model.rotary_emb(torch.zeros(1,device=device,dtype=torch.float32),p); r=cos.size(-1)
    x=k[...,:r].float(); a,b=x.chunk(2,-1); return torch.cat([(x*cos[:,None]+torch.cat([-b,a],-1)*sin[:,None]).to(k.dtype),k[...,r:]],-1)
# ---------- compressed stores: one row of bytes per token, so any set of tokens can be fetched ----------
STEP={0:1.,1:1.596,2:.9957,3:.586,4:.3352,5:.1881,6:.1041,7:.0569,8:.0308}      # best step of a uniform quantiser for a normal distribution
LOSS={0:1.,1:.3634,2:.1188,3:.03744,4:.01154,5:.0035,6:.00104,7:.0003,8:.00009}   # and the share of the variance it loses
WEIGHTS16=[(a,b) for a in range(len(ATT)) for b in (0,1)]                         # every attention layer, keys then values
def pack(bits):
    n,m=bits.shape; x=F.pad(bits,(0,-m%8)).view(n,-1,8); return (x<<torch.arange(8,device=x.device,dtype=torch.uint8)).sum(-1).to(torch.uint8)
def unpack(b,m): return ((b[:,:,None]>>torch.arange(8,device=b.device,dtype=torch.uint8))&1).flatten(1)[:,:m]
class Four:
    """Plain 4-bit KV. Every group of 64 numbers has its own smallest value and step. Needs no calibration."""
    G=64; extra_bytes=0
    def __init__(self): self.row=len(WEIGHTS16)*H*(D//2+4*(D//self.G))
    def encode(self,x):                                # x: tokens, layers, keys/values, heads, numbers per head (keys without position)
        n=x.size(0); g=x.float().reshape(n,-1,self.G); low=g.amin(-1).half(); step=((g.amax(-1)-low.float())/15).clamp(min=1e-6).half().clamp(min=1e-6)
        q=((g-low.float()[...,None])/step.float()[...,None]).round().clamp(0,15).to(torch.uint8); q=q[...,::2]|(q[...,1::2]<<4)
        return torch.cat([q.flatten(1),torch.stack([low,step],-1).flatten(1).contiguous().view(torch.uint8).view(n,-1)],1)
    def decode(self,r):
        n=r.size(0); groups=len(WEIGHTS16)*H*D//self.G; cut=groups*self.G//2; q=r[:,:cut]; q=torch.stack([q&15,q>>4],-1).view(n,groups,self.G).float()
        s=r[:,cut:].contiguous().view(torch.float16).view(n,groups,2).float(); return (q*s[...,1:]+s[...,:1]).to(model.dtype).view(n,len(ATT),2,H,D)
class Transform:
    """KVTC's idea with fixed-size rows: rotate to independent directions learned from ordinary books, then give bits to the directions that matter."""
    def __init__(self,samples,ratio):
        full=len(WEIGHTS16)*H*D*2; budget=int(full/ratio); bits=(budget-3*len(WEIGHTS16))*8; self.parts=[]; gains=[]; basis=[]
        for w,(a,b) in enumerate(WEIGHTS16):
            x=samples[:,a,b].flatten(1).float().to(device); mid=x.mean(0); x=x-mid; x=x/x.pow(2).mean(1,keepdim=True).sqrt().clamp(min=1e-6)
            value,vector=torch.linalg.eigh((x.T@x/len(x)).double().cpu()); value=value.flip(0).clamp(min=0); basis.append((mid,vector.flip(1).float(),value.sqrt().float()))
            v=value.numpy(); gains+=[(v[c]*(LOSS[k]-LOSS[k+1]),w,c) for c in range(len(v)) for k in range(8)]
        gains.sort(reverse=True); given=[Counter() for _ in WEIGHTS16]
        for _,w,c in gains[:bits]: given[w][c]+=1          # each bit goes where it removes the most error
        self.row=0; self.extra_bytes=0
        for w,(mid,vector,sd) in enumerate(basis):
            keep=sorted(given[w]); b=torch.tensor([given[w][c] for c in keep]); step=torch.tensor([STEP[int(x)] for x in b])*sd[keep]
            which=torch.repeat_interleave(torch.arange(len(keep)),b); shift=torch.cat([torch.arange(int(x)) for x in b]) if len(b) else b
            p=dict(mid=mid.to(model.dtype),v=vector[:,keep].to(model.dtype).to(device),step=step.to(device),b=b.to(device),which=which.to(device),shift=shift.to(device),m=len(which),at=self.row)
            p['size']=2+(len(which)+7)//8; self.row+=p['size']; self.extra_bytes+=p['v'].nbytes+p['mid'].nbytes+p['which'].nbytes+p['shift'].nbytes; self.parts.append(p)
        self.used=[len(p['b']) for p in self.parts]; self.bits=[p['m'] for p in self.parts]
    def encode(self,x):
        out=[]
        for (a,b),p in zip(WEIGHTS16,self.parts):
            y=x[:,a,b].flatten(1).float()-p['mid'].float(); size=y.pow(2).mean(1).sqrt().clamp(min=1e-6).half(); y=(y/size.float()[:,None])@p['v'].float()
            half=2.**(p['b']-1); q=torch.minimum((y/p['step']).floor()+half,2*half-1).clamp(min=0).to(torch.int32)
            out+=[size[:,None].contiguous().view(torch.uint8),pack(((q[:,p['which']]>>p['shift'])&1).to(torch.uint8))]
        return torch.cat(out,1)
    def decode(self,r):
        n=r.size(0); out=torch.empty(n,len(ATT),2,H,D,dtype=model.dtype,device=r.device)
        for (a,b),p in zip(WEIGHTS16,self.parts):
            z=r[:,p['at']:p['at']+p['size']]; size=z[:,:2].contiguous().view(torch.float16).float(); q=torch.zeros(n,len(p['b']),device=r.device)
            q.index_add_(1,p['which'],unpack(z[:,2:],p['m']).float()*2.**p['shift']); y=(q-2.**(p['b']-1)+.5)*p['step']
            out[:,a,b]=((y@p['v'].float().T)*size+p['mid'].float()).to(model.dtype).view(n,H,D)
        return out
def bare(x,where):
    """Take the position out of the keys of a set of tokens."""
    x=x.clone(); k=x[:,:,0].permute(1,2,0,3); x[:,:,0]=turn(k,[-w for w in where]).permute(2,0,1,3); return x
def book_samples(text,part=4096,skip=64):
    """KV of ordinary books, used once to learn the directions."""
    ids=encode(text); out=[]
    for at in range(0,len(ids)-part+1,part):
        c=prefill(ids[at:at+part]); x=torch.stack([torch.stack([c.layers[i].keys[0],c.layers[i].values[0]]) for i in ATT]).permute(3,0,1,2,4)
        out.append(bare(x,range(part))[skip:].cpu()); del c,x
    return torch.cat(out)
class Packed:
    """A compressed copy of a Store in CPU memory."""
    def __init__(self,codec,host):
        self.codec=codec; n=len(host); self.host=torch.empty((n,codec.row),dtype=torch.uint8,pin_memory=gpu); self.stage=torch.empty((STAGE,codec.row),dtype=torch.uint8,pin_memory=gpu)
        for at in range(0,n,512): x=host[at:at+512].to(device); self.host[at:at+512].copy_(codec.encode(bare(x,range(at,at+len(x)))))
    def fetch(self,where):
        k=len(where); assert k<=STAGE; torch.index_select(self.host,0,torch.tensor(where),out=self.stage[:k]); return self.codec.decode(self.stage[:k].to(device,non_blocking=True))
def bring_back(store,kept,where,s,n,close):
    """Recall tokens from any store. With `close`, all visible tokens get neighbouring positions. Returns the cache and the question's position."""
    x=store.fetch(where); k=len(where); target=list(range(s,s+k)) if close else where; packed=isinstance(store,Packed); new=DynamicCache(config=text_config)
    tail=kept.layers[ATT[0]].keys.size(2)-s; back=(s+k+tail)-n if close else 0; move=[t-(0 if packed else w) for t,w in zip(target,where)]
    for a,i in enumerate(ATT):
        old,mid=kept.layers[i],x[:,a].permute(1,2,0,3); key=mid[0][None]; last=old.keys[:,:,s:]
        if packed or close: key=turn(key,move)
        if close: last=turn(last,[back]*tail)
        new.update(torch.cat([old.keys[:,:,:s],key,last],2),torch.cat([old.values[:,:,:s],mid[1][None],old.values[:,:,s:]],2),i)
    for i in LIN: new.layers[i]=copy.deepcopy(kept.layers[i])
    return new,n+back
