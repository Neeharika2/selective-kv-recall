import re, string
from nltk.stem import PorterStemmer

CAP=64
NAMES={1:'multi-hop',2:'temporal',3:'open-domain',4:'single-hop',5:'adversarial'}
# The category is never shown to the model.
PROMPTS={
 'short':'Based on the conversation above, answer in a short phrase. Use exact words from the conversation '
         'when possible. Work out dates from the session dates. If the conversation does not contain the answer, '
         'reply unknown.\nQuestion: {}\nShort answer:'}
stem=PorterStemmer().stem
REFUSE=re.compile(r"\bunknown\b|not mentioned|no information|not (?:provided|specified|stated)|"
                  r"(?:does not|doesn't) (?:mention|contain|specify|say)")

def words(s):
    # LoCoMo normalisation: lower case, drop punctuation and articles, then stem.
    s=''.join(c for c in str(s).replace(',','').lower() if c not in string.punctuation)
    return [stem(w) for w in re.sub(r'\b(a|an|the|and)\b',' ',s).split()]

def f1(pred,gold):
    a,b=words(pred),words(gold)
    same=sum((Counter(a)&Counter(b)).values())
    return 2*same/(len(a)+len(b)) if same else 0.0

def score(pred,gold,cat):
    if cat==5: return float(bool(REFUSE.search(pred.lower())))
    if cat==3: gold=str(gold).split(';')[0].strip()
    if cat==1:
        parts=[p.strip() for p in pred.split(',')]
        return mean(max(f1(p,g.strip()) for p in parts) for g in str(gold).split(','))
    return f1(pred,gold)

def encode(s): return tok.encode(s,add_special_tokens=False)

def forward(ids,cache,pos):
    p=torch.arange(pos,pos+ids.size(1),device=device)[None]
    return model(ids,past_key_values=cache,position_ids=p,use_cache=True,logits_to_keep=1).logits[:,-1]

def prefill(text):
    ids=torch.tensor([encode(text)],device=device)
    cache=DynamicCache()
    for part in ids.split(512,1): model.model(part,past_key_values=cache,use_cache=True)
    return cache,ids.size(1)

def answer(cache,n,prompt):
    """Greedy decode, then crop the shared history cache back to n tokens."""
    assert cache.get_seq_length()==n
    ids=torch.tensor([encode(prompt+suffix)],device=device)
    out,pos,stop=[],n,'limit'
    for _ in range(CAP):
        logits=forward(ids,cache,pos)
        if not torch.isfinite(logits).all(): raise FloatingPointError('Nonfinite logits')
        pos+=ids.size(1)
        ids=logits.argmax(-1,keepdim=True)
        if ids.item() in tok.all_special_ids: stop='end'; break
        out.append(ids.item())
    cache.crop(n)
    return tok.decode(out).strip(),stop,len(out)

def run(convs,on_save=lambda rows:None):
    rows=[]
    def add(q,conv,context,mode,cache,n):
        text,stop,size=answer(cache,n,PROMPTS[mode].format(q['question']))
        rows.append(dict(id=q['id'],conv=conv,category=NAMES[q['category']],context=context,prompt=mode,
            question=q['question'],gold=q['gold'],answer=text,score=score(text,q['gold'],q['category']),
            refused=int(bool(REFUSE.search(text.lower()))),stop=stop,tokens=size,history_tokens=n))
    for c in convs:
        cache,n=prefill(c['history'])
        for q in c['qs']:
            for mode in PROMPTS: add(q,c['id'],'full',mode,cache,n)
        del cache
        empty,m=prefill(c['header'])
        for q in c['qs']:
            add(q,c['id'],'none','short',empty,m)
            if q['evidence']:
                short,k=prefill(c['header']+q['evidence'])
                add(q,c['id'],'evidence','short',short,k)
        on_save(rows)
        print(c['id'],'history tokens',n,'responses',len(rows),flush=True)
    return rows

def summarize(rows):
    table=[]
    groups=['answerable',*NAMES.values()]
    for context,mode in [('full','short'),('evidence','short'),('none','short')]:
        for g in groups:
            r=[x for x in rows if (x['context'],x['prompt'])==(context,mode)
               and (x['category']==g or g=='answerable' and x['category']!='adversarial')]
            if r: table.append(dict(context=context,prompt=mode,group=g,n=len(r),
                score=round(100*mean(x['score'] for x in r),2),refused_pct=round(100*mean(x['refused'] for x in r),1),
                capped_pct=round(100*mean(x['stop']=='limit' for x in r),1),mean_tokens=round(mean(x['tokens'] for x in r),1)))
    return table

def decision(rows):
    """Rule fixed before the run. Answerable questions, short prompt."""
    ix={(r['id'],r['context']):r['score'] for r in rows if r['prompt']=='short' and r['category']!='adversarial'}
    ids=sorted({i for i,_ in ix})
    d=[100*(ix[i,'full']-ix[i,'none']) for i in ids]
    rng=random.Random(0)
    boot=sorted(mean(rng.choices(d,k=len(d))) for _ in range(5000))
    e=[i for i in ids if (i,'evidence') in ix]
    res=dict(n=len(d),full_minus_none=round(mean(d),2),low95=round(boot[125],2),high95=round(boot[4874],2),
        evidence_n=len(e),evidence_minus_full=round(100*mean(ix[i,'evidence']-ix[i,'full'] for i in e),2) if e else None)
    res['usable']=res['full_minus_none']>=20 and res['low95']>=10
    return res

def save(rows):
    for name,data in [('answers',rows),('summary',summarize(rows))]:
        with (root/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    (root/'rows.json').write_text(json.dumps(rows,ensure_ascii=False))
    (root/'environment.json').write_text(json.dumps(dict(model='Qwen3-4B',torch=torch.__version__,
        transformers=transformers.__version__,cap=CAP,prompts=PROMPTS,responses=len(rows))))
    shutil.make_archive(str(root),'zip',root)
