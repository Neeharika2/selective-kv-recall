import math
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen_code
# Fixed before the run. Every selector returns K=4 chunks. Labels are scored on the question's own tokens.
SELECTORS=['mean','labels','exact','oracle','recent','bm25']
DECODE=['evidence',*SELECTORS]
DATED=['evidence','labels','bm25']      # LoCoMo only: same chunks plus their session date lines
REUSED=['full','removed','random']      # answers copied from Test 1

# Record the rotated queries and keys of the message in each attention layer.
if not hasattr(qwen_code,'original_rotary'): qwen_code.original_rotary=qwen_code.apply_rotary_pos_emb
TAPE=None
def recording_rotary(*a,**k):
    q,key=qwen_code.original_rotary(*a,**k)
    if TAPE is not None: TAPE.append((q[0],key[0]))
    return q,key
qwen_code.apply_rotary_pos_emb=recording_rotary

def probe(cache,prompt,n):
    global TAPE
    TAPE=[]
    forward(torch.tensor([prompt],device=device),cache,n)
    tape,TAPE=TAPE,None
    assert len(tape)==len(ATT)
    return tape

def make_labels(blocks):
    """[kv heads, chunks, 64, d] -> mean key, and mean plus the three longest keys."""
    b=blocks.float(); avg=b.mean(2,keepdim=True)
    top=b.norm(dim=-1).topk(3,dim=-1).indices
    return avg,torch.cat([avg,b.gather(2,top[...,None].expand(-1,-1,-1,b.size(-1)))],2)

def share(q,resident,message,bank,tokens):
    """Share of attention on each chunk, per chosen message token, averaged over query heads."""
    h,m,d=message.shape; groups=q.size(0)//h
    q=q.float().view(h,groups,m,d)[:,:,tokens]/math.sqrt(d)
    own=torch.einsum('hgtd,hmd->hgtm',q,message.float())
    own=own.masked_fill(torch.arange(m,device=q.device)[None]>tokens[:,None],-torch.inf)
    base=torch.cat([torch.einsum('hgtd,hrd->hgtr',q,resident.float()),own],-1).logsumexp(-1,keepdim=True)
    h,c,w,d=bank.shape
    chunk=torch.einsum('hgtd,hxd->hgtx',q,bank.float().reshape(h,c*w,d)).unflatten(-1,(c,w)).logsumexp(-1)+math.log(C/w)
    total=torch.logaddexp(base,chunk.logsumexp(-1,keepdim=True))
    return (chunk-total).exp().mean((0,1))      # [tokens, chunks]

def build_banks(full,s,m):
    out=[]
    for i in ATT:
        k=full.layers[i].keys[0]
        blocks=k[:,s:s+m*C].unflatten(1,(m,C)); mean_key,label=make_labels(blocks)
        out.append(dict(resident=torch.cat([k[:,:s],k[:,s+m*C:]],1),exact=blocks,mean=mean_key,labels=label))
    return out

def token_sets(prompt_text,question):
    enc=tok(prompt_text,add_special_tokens=False,return_offsets_mapping=True)
    a=prompt_text.index(question); b=a+len(question)
    ask=[i for i,(x,y) in enumerate(enc['offset_mapping']) if x<b and y>a]
    n=len(enc['input_ids'])
    return enc['input_ids'],dict(question=ask,message=list(range(n)),last=[n-1])

def rank_all(full,banks,prompt,sets,s,m,n):
    """Attention share per chunk for each scoring method and token set."""
    near=probe(view(full,positions([],s,m,n)),prompt,n)     # what a real system can see
    far=probe(view(full),prompt,n)                          # needs the full cache
    every=torch.arange(len(prompt),device=device); out={}
    for name,tape,bank in [('mean',near,'mean'),('labels',near,'labels'),('exact',near,'exact'),('oracle',far,'exact')]:
        x=sum(share(q[:],b['resident'],k,b[bank],every) for (q,k),b in zip(tape,banks))/len(banks)
        for kind,t in sets.items(): out[name,kind]=x[t].mean(0).cpu()
    return out

def top(scores): return sorted(torch.argsort(scores,descending=True,stable=True)[:K].tolist())

def bm25(texts,query,k=None):
    # Same settings as tools/bm25_coverage.py
    w=lambda t:re.findall('[a-z0-9]+',t.casefold())
    docs=[Counter(w(t)) for t in texts]; df=Counter(x for d in docs for x in d); N=len(docs)
    avg=sum(sum(d.values()) for d in docs)/N
    def one(d):
        norm=1.2*(.25+.75*sum(d.values())/avg)
        return sum(math.log1p((N-df[x]+.5)/(df[x]+.5))*d[x]*2.2/(d[x]+norm) for x in sorted(set(w(query))))
    sc=[one(d) for d in docs]
    return sorted(sorted(range(N),key=lambda i:(-sc[i],i))[:k or K])

def date_tokens(chunks,dates,off,s):
    keep=set()
    for j in chunks:
        start=off[s+j*C][0]
        a,b=[d for d in dates if d[0]<=start][-1]
        keep|={i for i,(x,y) in enumerate(off) if x<b and y>a}
    return keep

def run2(items,earlier,on_save=lambda rows,ranks:None):
    rows,ranks,began=[],[],time.time()
    for number,item in enumerate(items):
        locomo=item['task']=='locomo'
        ids,off,s,m=layout(item['history']); n=len(ids)
        full=prefill(ids); banks=build_banks(full,s,m)
        texts=tok.batch_decode([ids[s+j*C:s+(j+1)*C] for j in range(m)])
        for q in item['qs']:
            ev=evidence_chunks(q['spans'],off,s,m)
            text=(PROMPTS['short'].format(q['question']) if locomo else q['question'])+suffix
            prompt,sets=token_sets(text,q['question'])
            scores=rank_all(full,banks,prompt,sets,s,m,n)
            true=scores['oracle','question']; missing=float(true.sum())
            picks={x:top(scores[x,'question']) for x in ('mean','labels','exact','oracle')}
            picks.update(evidence=choose(q['id'],ev,m)[0],recent=list(range(m-K,m)),bm25=bm25(texts,q['question']))
            category=NAMES[q['category']] if locomo else q['category']
            common=dict(task=item['task'],history=item['id'],id=q['id'],category=category)
            chosen={(x,'question'):c for x,c in picks.items()}
            chosen.update({k:top(v) for k,v in scores.items()})
            for (x,kind),c in chosen.items():
                ranks.append(dict(common,selector=x,tokens=kind,chunks=c,evidence=ev,
                    covered=int(bool(ev) and set(ev)<=set(c)),hit=int(bool(set(ev)&set(c))),
                    attention_captured=float(true[c].sum())/missing,missing_true=missing,
                    missing_estimated=float(scores[x,kind].sum()) if (x,kind) in scores else None))
            for c in REUSED:
                old=earlier[q['id']][c]
                rows.append(dict(common,condition=c,question=q['question'],gold=q['gold'],answer=old['answer'],
                    score=old['score'],chunks=old['chunks'],old_evidence=bool(ev),visible_kv_mib=old['visible_kv_mib'],source='test1'))
            done={}
            for name in DECODE+[x+'+date' for x in DATED if locomo]:
                base=name.removesuffix('+date'); keep=set(positions(picks[base],s,m,n).tolist())
                if name!=base: keep|=date_tokens(picks[base],item['dates'],off,s)
                key=tuple(sorted(keep))
                if key not in done:        # identical selections share one answer
                    cache=view(full,torch.tensor(key,device=device))
                    kv=sum(cache.layers[i].keys.nbytes+cache.layers[i].values.nbytes for i in ATT)/2**20
                    done[key]=(*decode(cache,prompt,n,CAP if locomo else 32),kv)
                answer,stop,size,kv=done[key]
                rows.append(dict(common,condition=name,question=q['question'],gold=q['gold'],answer=answer,
                    score=grade(item['task'],q,answer),chunks=picks[base],old_evidence=bool(ev),visible_kv_mib=round(kv,2),source='test2'))
        del full,banks
        on_save(rows,ranks)
        if number<2 or number%5==4 or locomo:
            print(item['id'],'answers',len(rows),'minutes',round((time.time()-began)/60,1),flush=True)
    return rows,ranks

def summarize2(rows,ranks):
    out=[]
    for task in ('synthetic','locomo'):
        ok=usable(rows,task); ids={r['id'] for r in ok}
        for c in REUSED+DECODE+[x+'+date' for x in DATED]:
            r=[x for x in ok if x['condition']==c]
            if not r: continue
            z=[x for x in ranks if x['id'] in ids and x['selector']==c and x['tokens']=='question']
            pc=lambda f:round(100*mean(x[f] for x in z),1) if z else None
            out.append(dict(task=task,condition=c,n=len(r),score=round(100*mean(x['score'] for x in r),2),
                all_evidence_found=pc('covered'),some_evidence_found=pc('hit'),attention_captured=pc('attention_captured'),
                visible_kv_mib=round(mean(x['visible_kv_mib'] for x in r),1)))
    return out

def token_table(rows,ranks):
    """Which message tokens should be used for scoring? Exploratory, no answers generated."""
    out=[]
    for task in ('synthetic','locomo'):
        ids={r['id'] for r in usable(rows,task)}
        for x in ('mean','labels','exact','oracle'):
            for kind in ('question','message','last'):
                z=[r for r in ranks if r['id'] in ids and (r['selector'],r['tokens'])==(x,kind)]
                if z: out.append(dict(task=task,selector=x,tokens=kind,n=len(z),all_evidence_found=round(100*mean(r['covered'] for r in z),1),
                    some_evidence_found=round(100*mean(r['hit'] for r in z),1),attention_captured=round(100*mean(r['attention_captured'] for r in z),1)))
    return out

def compare2(rows):
    out=[]
    pairs=[('labels','removed'),('labels','random'),('labels','recent'),('labels','mean'),('labels','bm25'),('exact','labels'),
           ('oracle','labels'),('evidence','labels'),('bm25','removed'),('evidence','bm25'),
           ('evidence+date','evidence'),('labels+date','labels'),('bm25+date','bm25')]
    for task in ('synthetic','locomo'):
        ix={(x['id'],x['condition']):100*x['score'] for x in usable(rows,task)}; ids=sorted({i for i,_ in ix})
        for a,b in pairs:
            if not ids or (ids[0],a) not in ix: continue
            d=[ix[i,a]-ix[i,b] for i in ids]; rng=random.Random(0)
            boot=sorted(mean(rng.choices(d,k=len(d))) for _ in range(4000))
            out.append(dict(task=task,comparison=f'{a} - {b}',n=len(d),points=round(mean(d),2),low95=round(boot[100],2),
                high95=round(boot[3899],2),wins=sum(x>0 for x in d),losses=sum(x<0 for x in d)))
    return out

def verdict2(rows,ranks):
    """Rule fixed before the run. Judges the proposal's labels (mean + 3 keys)."""
    t={(x['task'],x['condition']):x for x in summarize2(rows,ranks)}
    c={(x['task'],x['comparison']):x for x in compare2(rows)}; res={}
    for task in ('synthetic','locomo'):
        if (task,'labels') not in t: continue
        g=lambda k:t[task,k]['score']; loss=g('evidence')-g('removed')
        part=100*(g('labels')-g('removed'))/loss if loss>0 else 0
        beats=all(c[task,f'labels - {x}']['low95']>0 for x in ('random','recent'))
        mass=t[task,'labels']['attention_captured']
        res[task]=dict(answer_loss_recovered_pct=round(part,1),beats_random_and_recent=beats,
            attention_captured_pct=mass,attention_target_met=mass>=50 and mass>=2*t[task,'recent']['attention_captured'],
            labels='PASS' if part>=50 and beats else 'PARTIAL' if beats else 'FAIL')
    return res

def drift(rows,earlier):
    e=[r for r in rows if r['condition']=='evidence']
    return dict(n=len(e),same_chunks=sum(r['chunks']==earlier[r['id']]['evidence']['chunks'] for r in e),
        same_answers=sum(r['answer']==earlier[r['id']]['evidence']['answer'] for r in e))

def save2(rows,ranks):
    for name,data in [('answers',rows),('ranks',ranks),('summary',summarize2(rows,ranks)),
                      ('comparisons',compare2(rows)),('token_choice',token_table(rows,ranks))]:
        if data:
            with (root/f'{name}.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    (root/'rows.json').write_text(json.dumps(rows,ensure_ascii=False)); (root/'ranks.json').write_text(json.dumps(ranks))
    (root/'environment.json').write_text(json.dumps(dict(model='Qwen/Qwen3.5-4B',revision=REVISION,torch=torch.__version__,
        transformers=transformers.__version__,dtype=str(model.dtype),chunk=C,recent=W,k=K,answers=len(rows))))
    shutil.make_archive(str(root),'zip',root)
