import random, json, re
from pathlib import Path
from collections import defaultdict,Counter

def locomo_source(path):
    raw=json.loads(Path(path).read_text())
    assert len(raw)==10
    random.Random(0).shuffle(raw)
    output=[]
    strata=defaultdict(list)
    for j,sample in enumerate(raw[:5]):
        c=sample['conversation']
        text="<|im_start|>system\nAnswer briefly using only the conversation. If the answer is missing, say unknown.<|im_end|>\n<|im_start|>user\n"
        i=1
        while f'session_{i}' in c:
            text+=c[f'session_{i}_date_time']+'\n'
            for t in c[f'session_{i}']:
                text+=t['speaker']+': '+t['text']+'\n'
            i+=1
        output.append(dict(id=sample['sample_id'],history=text,qs=[]))
        for k,r in enumerate(sample['qa']):
            cat=int(r['category'])
            q=dict(id=f"{sample['sample_id']}-{k}",category=cat,question=r['question'])
            if j<2: output[j]['qs'].append(q)
            else:
                q['gold']='unknown' if cat==5 else str(r['answer'])
                strata[cat].append((j,q))
    total=sum(map(len,strata.values()))
    counts={k:100*len(v)//total for k,v in strata.items()}
    for k in sorted(counts,key=lambda k:-(100*len(strata[k])%total))[:100-sum(counts.values())]:
        counts[k]+=1
    rng=random.Random(0)
    for k in sorted(counts):
        for j,q in rng.sample(strata[k],counts[k]): output[j]['qs'].append(q)
    assert sum(len(c['qs']) for c in output[2:])==100
    return output

def custom(seed,index):
    rng=random.Random(seed*100000+index)
    words='Birch Brook Cedar Cloud Dawn Delta Fern Flint Frost Glen Lake Maple Mist Oak Pearl Pine Reed Ridge Rose Sage Snow Spring Stone Vale West Wind'.split()
    # Sample unique project pairs across calibration and evaluation.
    pairs=[a+' '+b for a in words for b in words if a!=b]
    random.Random(42).shuffle(pairs)
    offset=4*(index+100*seed)
    names=pairs[offset:offset+4]
    topics=[n+' '+suffix for suffix in ('Park','Port') for n in names]
    sites=rng.sample('amber bronze coral jade lilac olive ruby silver teal violet azure ivory beige crimson'.split(),8)
    codes=rng.sample(range(1000,9990,10),4)
    codes+= [x+1 for x in codes]
    header="<|im_start|>system\nRead the project notes. Answer with the requested value only.<|im_end|>\n<|im_start|>user\n"
    h=header
    target=rng.randrange(3)
    field='code' if index%2 else 'color'
    for i,topic in enumerate(topics):
        h+=f"Session {i+1}. Project {topic}.\n"
        for j in range(44):
            if j==6:
                record=f"Lea: The access code for {topic} is {codes[i]}. The badge color for {topic} is {sites[i]}.\n"
                if i==target:
                    start=len(h)
                    short=header+record
                    stop=start+len(record.rstrip())
                h+=record
            a=rng.choice(['chairs','maps','reports','lamps','tents','badges','plans','photos'])
            b=rng.choice(['south entrance','main office','north gate','meeting room','central hall'])
            h+=f"Sam: We checked the {a} at the {b} on day {j+1}.\nLea: I recorded the update in our notes.\n"
    question=f"What is the {'access code' if field=='code' else 'badge color'} for {topics[target]}?"
    gold=str(codes[target]) if field=='code' else sites[target]
    uid=f"custom-{seed}-{index}"
    return dict(id=uid,history=h,short=short,span=[start,stop],qs=[dict(id=uid,category=field,question=question,gold=gold)])
