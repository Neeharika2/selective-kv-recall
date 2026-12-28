import hashlib,struct,re,random
from bisect import bisect_right
from collections import Counter

def sample(split,i):
    if split=='original':
        return custom(0,i)
    # Unused pair indices 200..399, disjoint from evaluation and calibration.
    rec=custom(0,50+i)
    q=rec['qs'][0]
    project=q['question'].split(' for ')[-1].rstrip('?')
    question_templates={
      'code':['Which PIN opens {}?', 'Give me the entry number for {}.', 'For {}, what is the access code?'],
      'color':['Which hue is on the badge at {}?', 'Tell me the badge colour of {}.', 'For {}, what color is the badge?']}
    q['question']=question_templates[q['category']][(i//2)%3].format(project)
    start,stop=rec['span']
    target_line=rec['history'][start:stop]
    lines=rec['history'].splitlines(keepends=True)
    rng=random.Random(4300+i)
    rebuilt=[]
    for line in lines:
        if line.startswith('Session '):
            name=line.split('Project ')[1].strip().rstrip('.')
            index=0
        if line.startswith('Lea: The access code'):
            continue
        if line.startswith('Sam:'):
            if index in (1,10,18,29,36,41):
                rebuilt.append(f'Lea: We discussed the schedule for {name} today.\n')
            index+=1
        rebuilt.append(line)
    # Relocate every record independently, including the distractor records.
    facts=[s for s in lines if s.startswith('Lea: The access code')]
    boundaries=[j for j,s in enumerate(rebuilt) if s.startswith('Session ')]
    assert len(facts)==len(boundaries)==8
    for j,line in reversed(list(zip(boundaries,facts))):
        rebuilt.insert(j+rng.randrange(5,70),line)
    rec['history']=''.join(rebuilt)
    a=rec['history'].index(target_line)
    rec['span']=[a,a+len(target_line)]
    return rec

def field_mask(text):
    code=bool(re.search(r'\b(code|pin|entry number)\b',text,re.I))
    color=bool(re.search(r'\b(colou?r|hue)\b',text,re.I))
    return int(code)+2*int(color)

def key(text):
    return hashlib.blake2b(text.lower().encode(),digest_size=8).digest()

entry=struct.Struct('<8sHHB')
def index_history(history,offsets,off):
    # One packed posting per name per line, no stored values or project strings.
    ends=[b for a,b in offsets]
    starts=[a for a,b in offsets]
    from bisect import bisect_left
    buf=bytearray()
    for line in re.finditer(r'[^\n]+',history):
        names=set(re.findall(r'(?=\b([A-Z][a-z]+ [A-Z][a-z]+ [A-Z][a-z]+)\b)',line.group()))
        if not names: continue
        first=max(0,(bisect_right(ends,line.start())-S)//C)
        last=min(off-1,(bisect_left(starts,line.end())-1-S)//C)
        if first<=last:
            for name in sorted(names):
                buf.extend(entry.pack(key(name),first,last,field_mask(line.group())))
    return bytes(buf)

def candidates(index,question,use_field):
    words=re.findall('[a-z]+',question.lower())
    lookup={key(' '.join(words[i:i+3])) for i in range(len(words)-2)}
    field=field_mask(question)
    hits=[(a,b) for h,a,b,m in entry.iter_unpack(index)
          if h in lookup and (not use_field or m&field)]
    return list(dict.fromkeys(c for a,b in reversed(hits) for c in range(a,b+1)))

def pick(hits,fallback):
    result=tuple(sorted(list(dict.fromkeys([*hits,*fallback]))[:4]))
    assert len(result)==4
    return result

def automatic(index,question,off,m2):
    names=candidates(index,question,False)
    tagged=candidates(index,question,True)
    recent=range(off-1,off-5,-1)
    choices={'name':pick(names,recent),'name_field':pick(tagged,recent)}
    if m2 is not None:
        choices.update(M2=pick([],m2),hybrid=pick(tagged,m2))
    return choices

def evidence_for(offsets,span,off):
    a,b=span
    evidence=sorted({(i-S)//C for i,(x,y) in enumerate(offsets) if y>a and x<b})
    assert 0<=evidence[0]<=evidence[-1]<off and len(evidence)<=4
    return evidence
