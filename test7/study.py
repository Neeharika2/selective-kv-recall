import numpy as np
SKIP=set('a an the is are was were be been do does did to of in on at for with and or what when where who which how why has have had her his their its it that this he she they by from as about'.split())
roots=lambda t:[stem(w) for w in re.findall('[a-z0-9]+',t.casefold()) if w not in SKIP]
CONDITIONS=['full','now4','new4','new8','new8_date','new16_date','now4_random4','correct8_date','rag8_date']

def chunk_dates(dates,off,s,m,h):
    """Session date text that applies to each chunk."""
    out=[]
    for j in range(m): out.append([h[a:b].strip() for a,b in dates if a<=off[s+j*C][0]][-1:] or [''])
    return [x[0] for x in out]

def better_index(h,off,s,m,when,pad=130):
    """Each chunk is searched together with its date and 130 characters on both sides. Only the chunk itself is recalled."""
    docs=[Counter(roots(when[j]+'\n'+h[max(0,off[s+j*C][0]-pad):off[s+(j+1)*C-1][1]+pad])) for j in range(m)]
    df=Counter(x for d in docs for x in d); size=[sum(d.values()) for d in docs]; avg=sum(size)/m
    def search(question,k):
        w=sorted(set(roots(question)))
        sc=[sum(math.log1p((m-df[x]+.5)/(df[x]+.5))*d[x]*2.2/(d[x]+1.2*(.25+.75*l/avg)) for x in w if d[x]) for d,l in zip(docs,size)]
        return sorted(sorted(range(m),key=lambda i:(-sc[i],i))[:k])
    return search

def run7(items,on_save=lambda rows:None):
    rows,began=[],time.time()
    for item in items:
        h=item['history']; ids,off,s,m=layout(h); n=len(ids); full=prefill(ids)
        texts=tok.batch_decode([ids[s+j*C:s+(j+1)*C] for j in range(m)]); when=chunk_dates(item['dates'],off,s,m,h); search=better_index(h,off,s,m,when)
        date_at=[(a,[i for i in range(s,s+m*C) if off[i][0]<b and off[i][1]>a]) for a,b in item['dates']]
        def date_kv(chunks):                    # KV of the date line of every session that a chunk belongs to
            keep=set()
            for j in chunks:
                before=[t for a,t in date_at if a<=off[s+j*C][0]]
                if before: keep|=set(before[-1])
            return keep
        for q in item['qs']:
            ev=evidence_chunks(q['spans'],off,s,m); rng=random.Random(q['id']); prompt=encode(PROMPTS['short'].format(q['question'])+suffix)
            now=bm25(texts,q['question']); picks=dict(now4=now,new4=search(q['question'],4),new8=search(q['question'],8),new16_date=search(q['question'],16))
            picks['new8_date']=picks['rag8_date']=picks['new8']; picks['now4_random4']=sorted(now+rng.sample([j for j in range(m) if j not in now],4))
            rest=[j for j in range(m) if j not in ev]; picks['correct8_date']=sorted(ev+rng.sample(rest,max(0,8-len(ev))))
            for c in CONDITIONS:
                ch=picks.get(c); mib=None
                if c=='rag8_date':
                    body=INTRO+GAP.join(when[j]+'\n'+texts[j] for j in ch)+RECENT; front=ids[:s]+encode(body)+ids[s+m*C:]
                    r=reply(DynamicCache(config=text_config),front+prompt,0)
                else:
                    keep=None
                    if ch is not None:
                        keep=set(positions(ch,s,m,n).tolist())|(date_kv(ch) if c.endswith('_date') else set()); keep=torch.tensor(sorted(keep),device=device)
                    cache=view(full,keep); mib=sum(cache.layers[i].keys.nbytes+cache.layers[i].values.nbytes for i in ATT)/2**20; r=reply(cache,prompt,n)
                rows.append(dict(part=item['part'],chat=item['id'],id=q['id'],category=NAMES[q['category']],condition=c,question=q['question'],gold=q['gold'],
                    answer=r['answer'],score=score(r['answer'],q['gold'],q['category']),ms=r['ms'],visible_kv_mib=mib,chunks=ch,old_evidence=bool(ev),
                    all_found=None if ch is None or not ev else float(set(ev)<=set(ch))))
        del full; gc.collect(); on_save(rows)
        print(item['id'],'answers',len(rows),'minutes',round((time.time()-began)/60,1),flush=True)
    return rows

known=lambda rows,part:[r for r in rows if r['part'] in part and r['old_evidence'] and r['category']!='adversarial']
PARTS={'new chats':('new',),'earlier chats':('earlier',),'all':('new','earlier')}
def table7(rows):
    out=[]
    for name,part in PARTS.items():
        for c in CONDITIONS:
            r=[x for x in known(rows,part) if x['condition']==c]; t=[x['score'] for x in rows if x['part'] in part and x['condition']==c and x['category']=='adversarial']
            if not r: continue
            by=lambda k:round(100*mean([x['score'] for x in r if x['category']==k] or [0]),1)
            out.append(dict(chats=name,condition=c,n=len(r),score=round(100*mean(x['score'] for x in r),1),single=by('single-hop'),multi=by('multi-hop'),dates=by('temporal'),
                trick_refused=round(100*mean(t),1) if t else None,all_found_pct=None if c=='full' else round(100*mean(x['all_found'] for x in r),1),
                visible_kv_mib=None if r[0]['visible_kv_mib'] is None else round(mean(x['visible_kv_mib'] for x in r),1),answer_ms=round(median(x['ms'] for x in r))))
    return out

PAIRS=[('new8_date','now4'),('new8_date','now4_random4'),('new4','now4'),('new8','new4'),('new8_date','new8'),('new16_date','new8_date'),
       ('new8_date','rag8_date'),('full','new8_date'),('correct8_date','new8_date')]
def compare7(rows,reps=4000):
    out=[]
    for name,part in PARTS.items():
        ix={(x['id'],x['condition']):100*x['score'] for x in known(rows,part)}; ids=sorted({i for i,_ in ix})
        if not ids: continue
        pick=np.random.default_rng(0).integers(0,len(ids),(reps,len(ids)))
        for a,b in PAIRS:
            d=np.array([ix[i,a]-ix[i,b] for i in ids]); z=d[pick].mean(1)
            out.append(dict(chats=name,comparison=f'{a} - {b}',n=len(ids),points=round(float(d.mean()),1),low=round(float(np.quantile(z,.025)),1),high=round(float(np.quantile(z,.975)),1),
                wins=int((d>0).sum()),losses=int((d<0).sum())))
    return out

def verdict7(table,compared):
    """Rule fixed before the run. Uses only the two chats that did not choose the search."""
    t={r['condition']:r for r in table if r['chats']=='new chats'}; c={r['comparison']:r for r in compared if r['chats']=='new chats'}
    gain,control=c['new8_date - now4'],c['new8_date - now4_random4']; lost=t['now4']['trick_refused']-t['new8_date']['trick_refused']
    if gain['points']>=5 and gain['low']>0 and control['low']>0 and lost<=10: d='BETTER SEARCH WORKS: use it from now on'
    elif gain['low']>0: d='PARTLY: better answers, but not clearly from the search, too small, or with more wrong answers to trick questions'
    else: d='BETTER SEARCH DOES NOT IMPROVE ANSWERS'
    gap=t['full']['score']-t['now4']['score']
    return dict(gain=gain['points'],trick_points_lost=round(lost,1),gap_to_full_closed_pct=round(100*gain['points']/gap) if gap>0 else None,decision=d)

def same_as_test4(rows,old):
    r=[x for x in rows if x['condition']=='now4' and x['id'] in old]; return f"{sum(x['answer']==old[x['id']] for x in r)} of {len(r)}"

def save7(rows,extra=None):
    (root/'rows.json').write_text(json.dumps(rows,ensure_ascii=False))
    for name,data in (extra or {}).items():
        with (root/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    (root/'environment.json').write_text(json.dumps(dict(model='Qwen/Qwen3.5-4B',revision=REVISION,torch=torch.__version__,transformers=transformers.__version__,chunk=C,recent=W,answers=len(rows))))
    shutil.make_archive(str(root),'zip',root)
