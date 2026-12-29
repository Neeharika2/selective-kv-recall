"""New synthetic development set. Facts are spread over the whole chat and half the questions are reworded."""
import random
FIRST='Harbor Meadow Copper Silent Golden Northern Velvet Hidden Marble Crystal Summer Winter Thunder Willow Falcon Orchid'.split()
SECOND='Bridge Tower Garden Library Museum Station Theatre Market Studio Clinic Workshop Gallery Archive Pavilion'.split()
COLORS='amber bronze coral jade lilac olive ruby silver teal violet azure ivory beige crimson'.split()
FACT={'code':'The access code for {} is {}.','color':'The badge color for {} is {}.'}
ASK={('code','same'):'What is the access code for {}?',('code','reworded'):'Which four digits unlock the door at {}?',
     ('color','same'):'What is the badge color for {}?',('color','reworded'):'What shade are the passes people wear at {}?'}

def make(i,n=60,lines=320):
    rng=random.Random(90000+i)
    names=[f'{a} {b}' for a,b in zip(rng.sample(FIRST,8),rng.sample(SECOND,8))]
    codes=rng.sample(range(1000,9999),8); colors=rng.sample(COLORS,8)
    kind='code' if i%2 else 'color'; wording='same' if i%4<2 else 'reworded'
    body=[]
    for j in range(lines):
        a=rng.choice('chairs maps reports lamps tents posters plans photos'.split())
        b=rng.choice(['south entrance','main office','north gate','meeting room','central hall'])
        body.append(f'Sam: We checked the {a} near the {b} on round {j+1}.\n')
        body.append(f'Lea: We talked about the schedule for {rng.choice(names)} again.\n' if j%9==4 else 'Lea: I recorded the update in our notes.\n')
    # Target facts step evenly from the start to 94% of the chat. All other facts land at random.
    order=list(range(n)); random.Random(7).shuffle(order)
    spots=[(int((order[i]+.5)/n*.94*len(body)),0,kind)]
    spots+=[(rng.randrange(int(.94*len(body))),p,k) for p in range(8) for k in ('code','color') if (p,k)!=(0,kind)]
    line=lambda p,k:'Lea: '+FACT[k].format(names[p],codes[p] if k=='code' else colors[p])+'\n'
    for at,p,k in sorted(spots,reverse=True): body.insert(at,line(p,k))
    head='<|im_start|>system\nRead the project notes. Answer with the requested value only.<|im_end|>\n<|im_start|>user\n'
    h=head+''.join(body); target=line(0,kind); assert h.count(target)==1
    a=h.index(target); uid=f'spread-{i}'
    q=dict(id=uid,category=kind,wording=wording,question=ASK[kind,wording].format(names[0]),
           gold=str(codes[0]) if kind=='code' else colors[0],spans=[[a,a+len(target)]])
    return dict(id=uid,task='synthetic',history=h,qs=[q])

def spread(n=60): return [make(i,n) for i in range(n)]
