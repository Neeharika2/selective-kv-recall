# %%
import csv, json, math, os, random, re, time, shutil
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
import torch, transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache

torch.set_grad_enabled(False)
if not torch.cuda.is_available():
    raise RuntimeError('Select GPU T4 x2 and start a new session.')
device='cuda:0'
root=Path('/kaggle/working/e45')
root.mkdir(exist_ok=True,parents=True)
paths=[]
for path in Path('/kaggle/input').rglob('config.json'):
    cfg=json.loads(path.read_text())
    if (cfg.get('model_type'),cfg.get('hidden_size'),cfg.get('num_hidden_layers'))==('qwen3',2560,36):
        paths.append(path.parent)
assert len(paths)==1, f'Attach just one Qwen3-4B model. Matching paths: {paths}'
model_dir=paths[0]
tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,
    dtype=torch.float16,attn_implementation='sdpa').eval().to(device)
assert model.config.model_type=='qwen3'
assert model.config.num_key_value_heads==8 and model.config.head_dim==128
print(torch.cuda.get_device_name(0),torch.__version__,transformers.__version__,model_dir)
print('Allocated after load (MiB)',round(torch.cuda.memory_allocated()/2**20))


# %%
# Preserve E4.3's cached history. Derive the assistant prefix from Qwen3's template.
marker='E44_USER_CONTENT'
template=tok.apply_chat_template([{'role':'user','content':marker}],tokenize=False,
                                 add_generation_prompt=True,enable_thinking=False)
suffix=template.split(marker,1)[1]
assert '<think>' in suffix and '</think>' in suffix, repr(suffix)
print('Non-thinking suffix',repr(suffix))
def prepare(q):
    ids=encode(q['question']+suffix)
    return dict(q,ids=ids,limit=32)

def check_prompt(rec):
    system,body=rec['history'].removeprefix('<|im_start|>system\n').split('<|im_end|>\n<|im_start|>user\n',1)
    q=rec['qs'][0]
    text=tok.apply_chat_template([dict(role='system',content=system),
        dict(role='user',content=body+q['question'])],tokenize=False,
        add_generation_prompt=True,enable_thinking=False)
    assert encode(text)==encode(rec['history'])+prepare(q)['ids']

C,S,W,K=64,4,256,4
def encode(s):
    return tok.encode(s,add_special_tokens=False)
def prefill(history):
    ids=torch.tensor([encode(history)],device=device)
    cache=DynamicCache()
    for part in ids.split(512,1):
        model.model(part,past_key_values=cache,use_cache=True)
    return [(l.keys,l.values) for l in cache.layers]

def forward(ids,past,n):
    pos=torch.arange(n,n+ids.size(1),device=device)[None,:]
    return model(ids,past_key_values=past,position_ids=pos,use_cache=True,logits_to_keep=1)


def start_measure():
    if device.startswith('cuda'):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()

def finish_measure(start):
    if device.startswith('cuda'):
        torch.cuda.synchronize()
        peak=torch.cuda.max_memory_allocated()/2**20
    else:
        peak=None
    return round(1000*(time.perf_counter()-start),3),peak



# %%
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

import shutil



colors=set('amber bronze coral jade lilac olive ruby silver teal violet azure ivory beige crimson'.split())

def single_value(text,category):
    words=re.findall(r'\b\w+\b',text.lower())
    found={w for w in words if (w in colors if category=='color' else re.fullmatch(r'\d{4}',w))}
    return next(iter(found)) if len(found)==1 else None

def grade(trace,q):
    custom_task=q['id'].startswith('custom-')
    result=dict(trace)
    for cap in ([8,32] if custom_task else [20]):
        text=tok.decode(trace['tokens'][:cap]).strip().lower().rstrip('.')
        result['answer'+str(cap)]=text
        result['limit'+str(cap)]=len(trace['tokens'])>=cap
        if custom_task:
            result['exact'+str(cap)]=int(text==q['gold'])
            result['value'+str(cap)]=int(single_value(text,q['category'])==q['gold'])
    assert custom_task
    return result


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



# %%
frozen={'custom-0-0': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [21, 22], 'question': 'What is the badge color for Sage Lake Park?', 'gold': 'ruby', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the badge color for sage lake park is **ruby**'}, 'hybrid': {'chunks': [0, 21, 22, 107], 'answer': 'ruby'}}, 'custom-0-1': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [2, 3], 'question': 'What is the access code for Glen Reed Park?', 'gold': '7670', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the access code for glen reed park is **7670**'}, 'hybrid': {'chunks': [0, 2, 3, 5], 'answer': '7670'}}, 'custom-0-2': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [40, 41], 'question': 'What is the badge color for Sage Brook Park?', 'gold': 'bronze', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the badge color for sage brook park is **bronze**'}, 'hybrid': {'chunks': [0, 3, 40, 41], 'answer': 'bronze'}}, 'custom-0-3': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [40, 41], 'question': 'What is the access code for Rose Wind Park?', 'gold': '5800', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the access code for rose wind park is **5800**'}, 'hybrid': {'chunks': [0, 5, 40, 41], 'answer': '5800'}}, 'custom-0-4': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [2, 3], 'question': 'What is the badge color for Birch Snow Park?', 'gold': 'jade', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the badge color for birch snow park is **jade**'}, 'hybrid': {'chunks': [0, 2, 3, 19], 'answer': 'jade'}}, 'custom-0-5': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [2, 3], 'question': 'What is the access code for Vale Snow Park?', 'gold': '3550', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the access code for vale snow park is **3550**'}, 'hybrid': {'chunks': [0, 2, 3, 70], 'answer': '3550'}}, 'custom-0-6': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [40, 41], 'question': 'What is the badge color for Snow Fern Park?', 'gold': 'bronze', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the badge color for snow fern park is **bronze**'}, 'hybrid': {'chunks': [0, 5, 40, 41], 'answer': 'bronze'}}, 'custom-0-7': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [2, 3], 'question': 'What is the access code for Mist Snow Park?', 'gold': '6960', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the access code for mist snow park is **6960**'}, 'hybrid': {'chunks': [0, 2, 3, 5], 'answer': '6960'}}, 'custom-0-8': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [21, 22], 'question': 'What is the badge color for Birch Glen Park?', 'gold': 'olive', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the badge color for birch glen park is **olive**'}, 'hybrid': {'chunks': [0, 2, 21, 22], 'answer': 'olive'}}, 'custom-0-9': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [21, 22], 'question': 'What is the access code for Snow Pine Park?', 'gold': '5740', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the access code for snow pine park is **5740**'}, 'hybrid': {'chunks': [0, 3, 21, 22], 'answer': '5740'}}, 'custom-0-10': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [40, 41], 'question': 'What is the badge color for Cedar Oak Park?', 'gold': 'ruby', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the badge color for cedar oak park is **ruby**'}, 'hybrid': {'chunks': [0, 3, 40, 41], 'answer': 'ruby'}}, 'custom-0-11': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [2, 3], 'question': 'What is the access code for Ridge Pearl Park?', 'gold': '6240', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the access code for ridge pearl park is **6240**'}, 'hybrid': {'chunks': [0, 2, 3, 5], 'answer': '6240'}}, 'custom-0-12': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [21, 22], 'question': 'What is the badge color for Delta Mist Park?', 'gold': 'lilac', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the badge color for delta mist park is **lilac**'}, 'hybrid': {'chunks': [0, 3, 21, 22], 'answer': 'lilac'}}, 'custom-0-13': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [2, 3], 'question': 'What is the access code for Ridge Pine Park?', 'gold': '3300', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the access code for ridge pine park is **3300**'}, 'hybrid': {'chunks': [0, 2, 3, 5], 'answer': '3300'}}, 'custom-0-14': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [40, 41], 'question': 'What is the badge color for Flint Sage Park?', 'gold': 'ivory', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the badge color for flint sage park is **ivory**'}, 'hybrid': {'chunks': [0, 2, 40, 41], 'answer': 'ivory'}}, 'custom-0-15': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [40, 41], 'question': 'What is the access code for Cloud Oak Park?', 'gold': '2500', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the access code for cloud oak park is **2500**'}, 'hybrid': {'chunks': [0, 5, 40, 41], 'answer': '2500'}}, 'custom-0-16': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [21, 22], 'question': 'What is the badge color for Oak Maple Park?', 'gold': 'silver', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the badge color for oak maple park is **silver**'}, 'hybrid': {'chunks': [0, 5, 21, 22], 'answer': 'silver'}}, 'custom-0-17': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [40, 41], 'question': 'What is the access code for West Maple Park?', 'gold': '4930', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the access code for west maple park is **4930**'}, 'hybrid': {'chunks': [0, 2, 40, 41], 'answer': '4930'}}, 'custom-0-18': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [21, 22], 'question': 'What is the badge color for Maple Snow Park?', 'gold': 'bronze', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the badge color for maple snow park is **bronze**'}, 'hybrid': {'chunks': [0, 5, 21, 22], 'answer': 'bronze'}}, 'custom-0-19': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [40, 41], 'question': 'What is the access code for Delta Flint Park?', 'gold': '6980', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the access code for delta flint park is **6980**'}, 'hybrid': {'chunks': [0, 2, 40, 41], 'answer': '6980'}}, 'custom-0-20': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [2, 3], 'question': 'What is the badge color for Cloud Rose Park?', 'gold': 'ivory', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the badge color for cloud rose park is **ivory**'}, 'hybrid': {'chunks': [0, 1, 2, 3], 'answer': 'ivory'}}, 'custom-0-21': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [40, 41], 'question': 'What is the access code for Mist Spring Park?', 'gold': '6240', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the access code for mist spring park is **6240**'}, 'hybrid': {'chunks': [0, 5, 40, 41], 'answer': '6240'}}, 'custom-0-22': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [2, 3], 'question': 'What is the badge color for Pearl Stone Park?', 'gold': 'coral', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the badge color for pearl stone park is **coral**'}, 'hybrid': {'chunks': [0, 2, 3, 5], 'answer': 'coral'}}, 'custom-0-23': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [2, 3], 'question': 'What is the access code for Pearl Ridge Park?', 'gold': '6420', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the access code for pearl ridge park is **6420**'}, 'hybrid': {'chunks': [0, 2, 3, 4], 'answer': '6420'}}, 'custom-0-24': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [2, 3], 'question': 'What is the badge color for Pearl Birch Park?', 'gold': 'ivory', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the badge color for pearl birch park is **ivory**'}, 'hybrid': {'chunks': [0, 2, 3, 5], 'answer': 'ivory'}}, 'custom-0-25': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [40, 41], 'question': 'What is the access code for Snow Brook Park?', 'gold': '1350', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the access code for snow brook park is **1350**'}, 'hybrid': {'chunks': [0, 5, 40, 41], 'answer': '1350'}}, 'custom-0-26': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [40, 41], 'question': 'What is the badge color for Spring Lake Park?', 'gold': 'azure', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the badge color for spring lake park is **azure**'}, 'hybrid': {'chunks': [0, 4, 40, 41], 'answer': 'azure'}}, 'custom-0-27': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [21, 22], 'question': 'What is the access code for Reed West Park?', 'gold': '9440', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the access code for reed west park is **9440**'}, 'hybrid': {'chunks': [0, 3, 21, 22], 'answer': '9440'}}, 'custom-0-28': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [2, 3], 'question': 'What is the badge color for West Oak Park?', 'gold': 'bronze', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the badge color for west oak park is **bronze**'}, 'hybrid': {'chunks': [0, 2, 3, 70], 'answer': 'bronze'}}, 'custom-0-29': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [2, 3], 'question': 'What is the access code for Wind Snow Park?', 'gold': '4520', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the access code for wind snow park is **4520**'}, 'hybrid': {'chunks': [0, 2, 3, 5], 'answer': '4520'}}, 'custom-0-30': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [2, 3], 'question': 'What is the badge color for Vale Sage Park?', 'gold': 'teal', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the badge color for vale sage park is **teal**'}, 'hybrid': {'chunks': [0, 2, 3, 5], 'answer': 'teal'}}, 'custom-0-31': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [2, 3], 'question': 'What is the access code for Spring Pearl Park?', 'gold': '6480', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the access code for spring pearl park is **6480**'}, 'hybrid': {'chunks': [0, 2, 3, 5], 'answer': '6480'}}, 'custom-0-32': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [21, 22], 'question': 'What is the badge color for Vale Delta Park?', 'gold': 'jade', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the badge color for vale delta park is **jade**'}, 'hybrid': {'chunks': [0, 3, 21, 22], 'answer': 'jade'}}, 'custom-0-33': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [40, 41], 'question': 'What is the access code for West Flint Park?', 'gold': '4280', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the access code for west flint park is **4280**'}, 'hybrid': {'chunks': [0, 3, 40, 41], 'answer': '7310'}}, 'custom-0-34': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [2, 3], 'question': 'What is the badge color for Maple Dawn Park?', 'gold': 'teal', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the badge color for maple dawn park is **teal**'}, 'hybrid': {'chunks': [0, 2, 3, 5], 'answer': 'teal'}}, 'custom-0-35': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [21, 22], 'question': 'What is the access code for Cloud Glen Park?', 'gold': '1630', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the access code for cloud glen park is **1630**'}, 'hybrid': {'chunks': [0, 3, 21, 22], 'answer': '1630'}}, 'custom-0-36': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [21, 22], 'question': 'What is the badge color for Oak Vale Park?', 'gold': 'amber', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the badge color for oak vale park is **amber**'}, 'hybrid': {'chunks': [0, 21, 22, 87], 'answer': 'amber'}}, 'custom-0-37': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [21, 22], 'question': 'What is the access code for Flint Mist Park?', 'gold': '9080', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the access code for flint mist park is **9080**'}, 'hybrid': {'chunks': [0, 2, 21, 22], 'answer': '9080'}}, 'custom-0-38': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [40, 41], 'question': 'What is the badge color for Stone Maple Park?', 'gold': 'beige', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the badge color for stone maple park is **beige**'}, 'hybrid': {'chunks': [0, 3, 40, 41], 'answer': 'beige'}}, 'custom-0-39': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [21, 22], 'question': 'What is the access code for Spring Flint Park?', 'gold': '1050', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the access code for spring flint park is **1050**'}, 'hybrid': {'chunks': [0, 2, 21, 22], 'answer': '1050'}}, 'custom-0-40': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [21, 22], 'question': 'What is the badge color for Pine Wind Park?', 'gold': 'violet', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the badge color for pine wind park is **violet**'}, 'hybrid': {'chunks': [0, 2, 21, 22], 'answer': 'violet'}}, 'custom-0-41': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [2, 3], 'question': 'What is the access code for Fern Delta Park?', 'gold': '9720', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the access code for fern delta park is **9720**'}, 'hybrid': {'chunks': [0, 2, 3, 68], 'answer': '9720'}}, 'custom-0-42': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [2, 3], 'question': 'What is the badge color for Pearl Flint Park?', 'gold': 'azure', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the badge color for pearl flint park is **azure**'}, 'hybrid': {'chunks': [0, 2, 3, 83], 'answer': 'azure'}}, 'custom-0-43': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [40, 41], 'question': 'What is the access code for Stone Lake Park?', 'gold': '7230', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the access code for stone lake park is **7230**'}, 'hybrid': {'chunks': [0, 4, 40, 41], 'answer': '7230'}}, 'custom-0-44': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [2, 3], 'question': 'What is the badge color for Reed Glen Park?', 'gold': 'ruby', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the badge color for reed glen park is **ruby**'}, 'hybrid': {'chunks': [0, 1, 2, 3], 'answer': 'ruby'}}, 'custom-0-45': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [21, 22], 'question': 'What is the access code for Lake Delta Park?', 'gold': '5950', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the access code for lake delta park is **5950**'}, 'hybrid': {'chunks': [0, 5, 21, 22], 'answer': '5950'}}, 'custom-0-46': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [2, 3], 'question': 'What is the badge color for Vale Stone Park?', 'gold': 'bronze', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the badge color for vale stone park is **bronze**'}, 'hybrid': {'chunks': [0, 2, 3, 6], 'answer': 'bronze'}}, 'custom-0-47': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [21, 22], 'question': 'What is the access code for Stone Flint Park?', 'gold': '5010', 'name_field': {'chunks': [21, 22, 131, 132], 'answer': 'the access code for stone flint park is **5010**'}, 'hybrid': {'chunks': [0, 5, 21, 22], 'answer': '5010'}}, 'custom-0-48': {'split': 'original', 'n': 9741, 'off': 133, 'evidence': [40, 41], 'question': 'What is the badge color for Cedar Glen Park?', 'gold': 'coral', 'name_field': {'chunks': [40, 41, 131, 132], 'answer': 'the badge color for cedar glen park is **coral**'}, 'hybrid': {'chunks': [0, 4, 40, 41], 'answer': 'coral'}}, 'custom-0-49': {'split': 'original', 'n': 9740, 'off': 133, 'evidence': [2, 3], 'question': 'What is the access code for Wind Reed Park?', 'gold': '1450', 'name_field': {'chunks': [2, 3, 131, 132], 'answer': 'the access code for wind reed park is **1450**'}, 'hybrid': {'chunks': [0, 2, 3, 19], 'answer': '1450'}}, 'custom-0-50': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [52], 'question': 'Which hue is on the badge at Pearl Glen Park?', 'gold': 'olive', 'name_field': {'chunks': [52, 140, 141, 142], 'answer': 'the badge color for pearl glen park is **olive**'}, 'hybrid': {'chunks': [0, 4, 8, 52], 'answer': 'olive'}}, 'custom-0-51': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [51], 'question': 'Which PIN opens Sage Snow Park?', 'gold': '5740', 'name_field': {'chunks': [51, 140, 141, 142], 'answer': 'the pin that opens sage snow park is the **access code** provided in the text.\n\nin the conversation, it states:\n\n> **lea:** the access'}, 'hybrid': {'chunks': [0, 2, 51, 93], 'answer': '5740'}}, 'custom-0-52': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [9, 10], 'question': 'Tell me the badge colour of Glen Oak Park.', 'gold': 'lilac', 'name_field': {'chunks': [9, 10, 141, 142], 'answer': 'the badge color for glen oak park is **lilac**'}, 'hybrid': {'chunks': [0, 1, 9, 10], 'answer': 'lilac'}}, 'custom-0-53': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [4, 5], 'question': 'Give me the entry number for Sage Ridge Park.', 'gold': '5650', 'name_field': {'chunks': [4, 5, 141, 142], 'answer': 'the entry number for sage ridge park is **5650**'}, 'hybrid': {'chunks': [0, 4, 5, 141], 'answer': '1'}}, 'custom-0-54': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [27], 'question': 'For Sage Flint Park, what color is the badge?', 'gold': 'silver', 'name_field': {'chunks': [27, 140, 141, 142], 'answer': 'for sage flint park, the badge color is **silver**'}, 'hybrid': {'chunks': [0, 2, 5, 27], 'answer': 'silver'}}, 'custom-0-55': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [26, 27], 'question': 'For Frost Flint Park, what is the access code?', 'gold': '8390', 'name_field': {'chunks': [26, 27, 141, 142], 'answer': 'the access code for frost flint park is **8390**'}, 'hybrid': {'chunks': [0, 4, 26, 27], 'answer': '8390'}}, 'custom-0-56': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [3, 4], 'question': 'Which hue is on the badge at Frost Stone Park?', 'gold': 'crimson', 'name_field': {'chunks': [3, 4, 141, 142], 'answer': 'the badge color for frost stone park is **crimson**'}, 'hybrid': {'chunks': [0, 3, 4, 5], 'answer': 'crimson'}}, 'custom-0-57': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [29], 'question': 'Which PIN opens Pearl Dawn Park?', 'gold': '5470', 'name_field': {'chunks': [29, 140, 141, 142], 'answer': 'the question asks, "which pin opens pearl dawn park?" however, based on the information provided in the text, there is no mention of a "pin"'}, 'hybrid': {'chunks': [0, 1, 29, 60], 'answer': 'the question asks for the pin that opens pearl dawn park, but the provided project notes do not mention any pin or access code related to pearl dawn park. the'}}, 'custom-0-58': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [31, 32], 'question': 'Tell me the badge colour of Pearl Snow Park.', 'gold': 'jade', 'name_field': {'chunks': [31, 32, 141, 142], 'answer': 'the badge color of pearl snow park is **jade**'}, 'hybrid': {'chunks': [0, 4, 31, 32], 'answer': 'jade'}}, 'custom-0-59': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [32], 'question': 'Give me the entry number for Cedar Pearl Park.', 'gold': '7960', 'name_field': {'chunks': [32, 140, 141, 142], 'answer': 'the entry number for cedar pearl park is **7960**'}, 'hybrid': {'chunks': [0, 1, 20, 32], 'answer': '1'}}, 'custom-0-60': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [9, 10], 'question': 'For Cloud Ridge Park, what color is the badge?', 'gold': 'lilac', 'name_field': {'chunks': [9, 10, 141, 142], 'answer': 'for cloud ridge park, the badge color is **lilac**'}, 'hybrid': {'chunks': [0, 9, 10, 74], 'answer': 'lilac'}}, 'custom-0-61': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [26, 27], 'question': 'For Vale West Park, what is the access code?', 'gold': '1280', 'name_field': {'chunks': [26, 27, 141, 142], 'answer': 'the access code for vale west park is **1280**'}, 'hybrid': {'chunks': [0, 1, 26, 27], 'answer': '1280'}}, 'custom-0-62': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [34, 35], 'question': 'Which hue is on the badge at Rose Cloud Park?', 'gold': 'coral', 'name_field': {'chunks': [34, 35, 141, 142], 'answer': 'the badge color for rose cloud park is **coral**'}, 'hybrid': {'chunks': [0, 4, 34, 35], 'answer': 'coral'}}, 'custom-0-63': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [21, 22], 'question': 'Which PIN opens Snow Vale Park?', 'gold': '1770', 'name_field': {'chunks': [21, 22, 141, 142], 'answer': 'the access code for snow vale park is **1770**. \n\ntherefore, the pin that opens snow vale park is **1770**'}, 'hybrid': {'chunks': [0, 5, 21, 22], 'answer': '1770'}}, 'custom-0-64': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [11], 'question': 'Tell me the badge colour of Birch Sage Park.', 'gold': 'silver', 'name_field': {'chunks': [11, 140, 141, 142], 'answer': 'the badge color of birch sage park is silver'}, 'hybrid': {'chunks': [0, 1, 5, 11], 'answer': 'silver'}}, 'custom-0-65': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [44, 45], 'question': 'Give me the entry number for Wind Delta Park.', 'gold': '4470', 'name_field': {'chunks': [44, 45, 141, 142], 'answer': 'the entry number for wind delta park is **4470**'}, 'hybrid': {'chunks': [0, 44, 45, 111], 'answer': '10'}}, 'custom-0-66': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [32, 33], 'question': 'For Cedar Ridge Park, what color is the badge?', 'gold': 'lilac', 'name_field': {'chunks': [32, 33, 141, 142], 'answer': 'for cedar ridge park, the badge color is **lilac**'}, 'hybrid': {'chunks': [0, 4, 32, 33], 'answer': 'lilac'}}, 'custom-0-67': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [8, 9], 'question': 'For Birch Vale Park, what is the access code?', 'gold': '7360', 'name_field': {'chunks': [8, 9, 141, 142], 'answer': 'the access code for birch vale park is **7360**'}, 'hybrid': {'chunks': [0, 1, 8, 9], 'answer': '7360'}}, 'custom-0-68': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [24], 'question': 'Which hue is on the badge at Delta Cloud Park?', 'gold': 'silver', 'name_field': {'chunks': [24, 140, 141, 142], 'answer': 'the badge color for delta cloud park is **silver**'}, 'hybrid': {'chunks': [0, 2, 24, 97], 'answer': 'silver'}}, 'custom-0-69': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [27, 28], 'question': 'Which PIN opens Mist Stone Park?', 'gold': '9130', 'name_field': {'chunks': [27, 28, 141, 142], 'answer': 'the access code for mist stone park is **9130**. \n\ntherefore, the pin that opens mist stone park is **9130**'}, 'hybrid': {'chunks': [0, 4, 27, 28], 'answer': '9130'}}, 'custom-0-70': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [52, 53], 'question': 'Tell me the badge colour of Pearl Lake Park.', 'gold': 'ivory', 'name_field': {'chunks': [52, 53, 141, 142], 'answer': 'the badge colour of pearl lake park is **ivory**'}, 'hybrid': {'chunks': [0, 4, 52, 53], 'answer': 'ivory'}}, 'custom-0-71': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [51], 'question': 'Give me the entry number for Mist Cloud Park.', 'gold': '6240', 'name_field': {'chunks': [51, 140, 141, 142], 'answer': 'the entry number for mist cloud park is **44**'}, 'hybrid': {'chunks': [0, 1, 3, 51], 'answer': '6240'}}, 'custom-0-72': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [7], 'question': 'For Cedar Dawn Park, what color is the badge?', 'gold': 'bronze', 'name_field': {'chunks': [7, 140, 141, 142], 'answer': 'for cedar dawn park, the badge color is **bronze**'}, 'hybrid': {'chunks': [0, 1, 4, 7], 'answer': 'bronze'}}, 'custom-0-73': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [52, 53], 'question': 'For Maple Cloud Park, what is the access code?', 'gold': '5980', 'name_field': {'chunks': [52, 53, 141, 142], 'answer': 'the access code for maple cloud park is **5980**'}, 'hybrid': {'chunks': [0, 5, 52, 53], 'answer': '5980'}}, 'custom-0-74': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [12], 'question': 'Which hue is on the badge at Oak Spring Park?', 'gold': 'crimson', 'name_field': {'chunks': [12, 140, 141, 142], 'answer': 'the badge color for oak spring park is **crimson**'}, 'hybrid': {'chunks': [0, 1, 4, 12], 'answer': 'crimson'}}, 'custom-0-75': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [26], 'question': 'Which PIN opens Flint Cloud Park?', 'gold': '9670', 'name_field': {'chunks': [26, 140, 141, 142], 'answer': 'the access code for **flint cloud park** is **9670**.\n\n**answer: 9670**'}, 'hybrid': {'chunks': [0, 1, 4, 26], 'answer': '9670'}}, 'custom-0-76': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [33], 'question': 'Tell me the badge colour of Pine Birch Park.', 'gold': 'silver', 'name_field': {'chunks': [33, 140, 141, 142], 'answer': 'the badge color of pine birch park is **silver**'}, 'hybrid': {'chunks': [0, 1, 3, 33], 'answer': 'silver'}}, 'custom-0-77': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [5, 6], 'question': 'Give me the entry number for Cedar Brook Park.', 'gold': '5870', 'name_field': {'chunks': [5, 6, 141, 142], 'answer': 'the entry number for cedar brook park is **5870**'}, 'hybrid': {'chunks': [0, 2, 5, 6], 'answer': '1'}}, 'custom-0-78': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [43], 'question': 'For Stone Rose Park, what color is the badge?', 'gold': 'bronze', 'name_field': {'chunks': [43, 140, 141, 142], 'answer': 'for stone rose park, the badge color is **bronze**'}, 'hybrid': {'chunks': [0, 1, 7, 43], 'answer': 'bronze'}}, 'custom-0-79': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [21, 22], 'question': 'For Frost Cedar Park, what is the access code?', 'gold': '6060', 'name_field': {'chunks': [21, 22, 141, 142], 'answer': 'for **frost cedar park**, the access code is **6060**'}, 'hybrid': {'chunks': [0, 4, 21, 22], 'answer': '6060'}}, 'custom-0-80': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [32, 33], 'question': 'Which hue is on the badge at West Pearl Park?', 'gold': 'ruby', 'name_field': {'chunks': [32, 33, 141, 142], 'answer': 'the badge color for west pearl park is **ruby**'}, 'hybrid': {'chunks': [0, 4, 32, 33], 'answer': 'ruby'}}, 'custom-0-81': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [49, 50], 'question': 'Which PIN opens Maple West Park?', 'gold': '2520', 'name_field': {'chunks': [49, 50, 141, 142], 'answer': 'the question asks for the **pin** that opens **maple west park**, but the information provided in the text does **not mention a pin** at all'}, 'hybrid': {'chunks': [0, 1, 49, 50], 'answer': '2520'}}, 'custom-0-82': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [31], 'question': 'Tell me the badge colour of Mist Rose Park.', 'gold': 'beige', 'name_field': {'chunks': [31, 140, 141, 142], 'answer': 'the badge color of mist rose park is **beige**'}, 'hybrid': {'chunks': [0, 1, 4, 31], 'answer': 'beige'}}, 'custom-0-83': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [2], 'question': 'Give me the entry number for Pearl Delta Park.', 'gold': '3170', 'name_field': {'chunks': [2, 140, 141, 142], 'answer': 'the entry number for pearl delta park is **3170**'}, 'hybrid': {'chunks': [0, 1, 2, 5], 'answer': '3170'}}, 'custom-0-84': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [45], 'question': 'For Ridge Reed Park, what color is the badge?', 'gold': 'amber', 'name_field': {'chunks': [45, 140, 141, 142], 'answer': 'for ridge reed park, the badge color is **amber**'}, 'hybrid': {'chunks': [0, 2, 5, 45], 'answer': 'amber'}}, 'custom-0-85': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [53], 'question': 'For Brook Ridge Park, what is the access code?', 'gold': '9660', 'name_field': {'chunks': [53, 140, 141, 142], 'answer': 'the access code for brook ridge park is **9660**'}, 'hybrid': {'chunks': [0, 1, 3, 53], 'answer': '9660'}}, 'custom-0-86': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [42], 'question': 'Which hue is on the badge at Stone Delta Park?', 'gold': 'amber', 'name_field': {'chunks': [42, 140, 141, 142], 'answer': 'the badge at stone delta park is **amber**'}, 'hybrid': {'chunks': [0, 3, 42, 95], 'answer': 'amber'}}, 'custom-0-87': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [13], 'question': 'Which PIN opens Glen Snow Park?', 'gold': '6560', 'name_field': {'chunks': [13, 140, 141, 142], 'answer': 'the pin that opens glen snow park is **6560**. this information was provided by lea in the conversation:  \n**"lea:'}, 'hybrid': {'chunks': [0, 4, 13, 88], 'answer': '6560'}}, 'custom-0-88': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [10, 11], 'question': 'Tell me the badge colour of Fern Maple Park.', 'gold': 'ruby', 'name_field': {'chunks': [10, 11, 141, 142], 'answer': 'the badge color for fern maple park is **ruby**'}, 'hybrid': {'chunks': [0, 4, 10, 11], 'answer': 'ruby'}}, 'custom-0-89': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [31], 'question': 'Give me the entry number for Dawn Mist Park.', 'gold': '5260', 'name_field': {'chunks': [31, 140, 141, 142], 'answer': 'the entry number for **dawn mist park** is **5260**'}, 'hybrid': {'chunks': [0, 1, 5, 31], 'answer': '13'}}, 'custom-0-90': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [33, 34], 'question': 'For Glen Wind Park, what color is the badge?', 'gold': 'ivory', 'name_field': {'chunks': [33, 34, 141, 142], 'answer': 'for glen wind park, the badge color is **ivory**'}, 'hybrid': {'chunks': [0, 3, 33, 34], 'answer': 'ivory'}}, 'custom-0-91': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [24, 25], 'question': 'For Spring Maple Park, what is the access code?', 'gold': '8600', 'name_field': {'chunks': [24, 25, 141, 142], 'answer': 'the access code for spring maple park is **8600**'}, 'hybrid': {'chunks': [0, 4, 24, 25], 'answer': '8600'}}, 'custom-0-92': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [13], 'question': 'Which hue is on the badge at Spring Glen Park?', 'gold': 'ruby', 'name_field': {'chunks': [13, 140, 141, 142], 'answer': 'the badge color for spring glen park is **ruby**'}, 'hybrid': {'chunks': [0, 4, 13, 102], 'answer': 'ruby'}}, 'custom-0-93': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [2], 'question': 'Which PIN opens Sage Delta Park?', 'gold': '2760', 'name_field': {'chunks': [2, 140, 141, 142], 'answer': 'the pin that opens sage delta park is **2760**. this is the access code provided by lea in the conversation'}, 'hybrid': {'chunks': [0, 2, 4, 97], 'answer': '2760'}}, 'custom-0-94': {'split': 'fresh', 'n': 10365, 'off': 143, 'evidence': [48, 49], 'question': 'Tell me the badge colour of Reed Stone Park.', 'gold': 'bronze', 'name_field': {'chunks': [48, 49, 141, 142], 'answer': 'the badge colour of reed stone park is **bronze**'}, 'hybrid': {'chunks': [0, 8, 48, 49], 'answer': 'bronze'}}, 'custom-0-95': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [52], 'question': 'Give me the entry number for Birch Frost Park.', 'gold': '7150', 'name_field': {'chunks': [52, 140, 141, 142], 'answer': 'the entry number for **birch frost park** is **7150**'}, 'hybrid': {'chunks': [0, 1, 4, 52], 'answer': '7'}}, 'custom-0-96': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [33, 34], 'question': 'For Wind Vale Park, what color is the badge?', 'gold': 'crimson', 'name_field': {'chunks': [33, 34, 141, 142], 'answer': 'for wind vale park, the badge color is **crimson**'}, 'hybrid': {'chunks': [0, 4, 33, 34], 'answer': 'crimson'}}, 'custom-0-97': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [4], 'question': 'For Glen Brook Park, what is the access code?', 'gold': '8600', 'name_field': {'chunks': [4, 140, 141, 142], 'answer': 'for glen brook park, the access code is **8600**'}, 'hybrid': {'chunks': [0, 1, 4, 92], 'answer': '8600'}}, 'custom-0-98': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [11], 'question': 'Which hue is on the badge at Ridge Lake Park?', 'gold': 'olive', 'name_field': {'chunks': [11, 140, 141, 142], 'answer': 'the badge color for ridge lake park is **olive**. therefore, the hue on the badge at ridge lake park is **olive**'}, 'hybrid': {'chunks': [0, 1, 3, 11], 'answer': 'olive'}}, 'custom-0-99': {'split': 'fresh', 'n': 10364, 'off': 143, 'evidence': [33], 'question': 'Which PIN opens Stone Pearl Park?', 'gold': '1880', 'name_field': {'chunks': [33, 140, 141, 142], 'answer': 'the access code for stone pearl park is **1880**. \n\ntherefore, the pin that opens stone pearl park is **1880**'}, 'hybrid': {'chunks': [0, 1, 4, 33], 'answer': '1880'}}}

# %%
from statistics import median

def plan(split,i):
    rec=sample(split,i)
    check_prompt(rec)
    q=prepare(rec['qs'][0])
    ref=frozen[q['id']]
    history=rec['history']
    ids=encode(history)
    n,off=len(ids),ref['off']
    assert ref['split']==split and ref['n']==n and ref['question']==q['question'] and ref['gold']==q['gold']
    assert n+len(q['ids'])+q['limit']<model.config.max_position_embeddings
    system=encode(history.split('<|im_start|>user',1)[0])
    stop=len(system)
    assert ids[:stop]==system and S<stop<=S+C and S+off*C<n
    assert tok.decode(system).endswith('Answer with the requested value only.<|im_end|>\n')
    groups={}
    for method in ('name_field','hybrid'):
        chunks=ref[method]['chunks']
        assert sorted(set(chunks))==chunks and len(chunks)==4 and 0<=chunks[0]<=chunks[-1]<off
        assert set(ref['evidence'])<=set(chunks)
        assert (0 in chunks)==(method=='hybrid')
        original=[t for j in chunks for t in range(S+j*C,S+(j+1)*C)]
        for mode in ('baseline','pinned'):
            selected=sorted(set(original).union(range(S,stop) if mode=='pinned' else ()))
            added=len(selected)-len(original)
            assert added==(stop-S if method=='name_field' and mode=='pinned' else 0)
            if mode=='pinned' or method=='hybrid':
                assert selected[:stop-S]==list(range(S,stop))
            assert max(selected)<S+off*C
            groups[method,mode]=selected
    assert groups['hybrid','baseline']==groups['hybrid','pinned']
    return rec,q,ref,stop,groups

def decode(prefix,n,off,q,selected):
    # Preserve the E4.4 start and tail. Selected positions contain no duplicates.
    start=start_measure()
    cache=DynamicCache()
    idx=torch.tensor(selected,device=device,dtype=torch.long)
    end=S+C*off
    for layer,(k,v) in enumerate(prefix):
        def subset(t):
            return torch.cat((t[:,:,:S],t.index_select(2,idx),t[:,:,end:]),2)
        cache.update(subset(k),subset(v),layer)
    assert cache.get_seq_length()==n-C*off+len(selected)
    ids=torch.tensor([q['ids']],device=device)
    output=[]
    pos=n
    stop='limit'
    for _ in range(q['limit']):
        out=forward(ids,cache,pos)
        pos+=ids.size(1)
        logits=out.logits[:,-1]
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite Qwen3 logits')
        ids=logits.argmax(-1,keepdim=True)
        token=ids.item()
        if token in tok.all_special_ids:
            stop='special_token'
            break
        output.append(token)
    raw=tok.decode(output)
    elapsed,peak=finish_measure(start)
    return grade(dict(tokens=output,raw=raw,stop=stop,decode_ms=elapsed,
                      peak_mib=peak,output_tokens=len(output)),q)

def evaluate(split,i):
    rec,q,ref,sys_len,groups=plan(split,i)
    start=start_measure()
    prefix=prefill(rec['history'])
    elapsed,peak=finish_measure(start)
    n,off=ref['n'],ref['off']
    assert prefix[0][0].size(2)==n
    per_token=sum(t.numel()*t.element_size() for pair in prefix for t in pair)//n
    records=[]
    # Rotate execution order across examples. Decode the identical control twice.
    order=list(groups)
    shift=(i+(2 if split=='fresh' else 0))%4
    for j,(method,mode) in enumerate(order[shift:]+order[:shift]):
        selected=groups[method,mode]
        ans=decode(prefix,n,off,q,selected)
        added=len(selected)-4*C
        records.append(dict(split=split,id=q['id'],category=q['category'],question=q['question'],
            gold=q['gold'],method=method,mode=mode,order=j,chunks=ref[method]['chunks'],
            evidence=ref['evidence'],system_tokens=sys_len,added_tokens=added,
            added_kv_bytes=added*per_token,visible_tokens=n-C*off+len(selected),
            prefill_ms=elapsed,prefill_peak_mib=peak,e44_match=ans['answer32']==ref[method]['answer'],
            **ans))
    return records

def paired(rows):
    ix={(r['id'],r['method'],r['mode']):r for r in rows}
    assert len(ix)==len(rows)
    pairs=[]
    for (uid,m,mode),a in ix.items():
        if mode!='baseline': continue
        b=ix[uid,m,'pinned']
        assert a['chunks']==b['chunks'] and a['question']==b['question']
        pairs.append(dict(split=a['split'],id=uid,method=m,category=a['category'],question=a['question'],
            gold=a['gold'],chunks=a['chunks'],baseline=a['answer32'],pinned=b['answer32'],
            exact_change=b['exact32']-a['exact32'],value_change=b['value32']-a['value32'],
            decode_change_ms=round(b['decode_ms']-a['decode_ms'],3),same_tokens=a['tokens']==b['tokens'],
            baseline_matches_e44=a['e44_match']))
    assert len(pairs)*2==len(rows)
    return pairs

def summarize(rows,pairs):
    table=[]
    for split in ('original','fresh','combined'):
        for m in ('name_field','hybrid'):
            ps=[r for r in pairs if r['method']==m and split in ('combined',r['split'])]
            if not ps: continue
            entry=dict(split=split,method=m,n=len(ps),
                baseline_differences=sum(not r['baseline_matches_e44'] for r in ps),
                changed_outputs=sum(not r['same_tokens'] for r in ps))
            for mode in ('baseline','pinned'):
                g=[r for r in rows if r['method']==m and r['mode']==mode and split in ('combined',r['split'])]
                assert len(g)==len(ps)
                for field in ('value32','exact32','limit32'):
                    entry[mode+'_'+field+'_pct']=round(100*mean(int(r[field]) for r in g),2)
                entry[mode+'_median_ms']=round(median(r['decode_ms'] for r in g),2)
                entry[mode+'_mean_tokens']=round(mean(r['output_tokens'] for r in g),2)
                entry[mode+'_extra_kv_bytes']=mean(r['added_kv_bytes'] for r in g)
            for key in ('exact','value'):
                changes=[r[key+'_change'] for r in ps]
                entry[key+'_wins']=changes.count(1)
                entry[key+'_losses']=changes.count(-1)
                entry[key+'_delta_pp']=round(100*mean(changes),2)
            entry['median_paired_ms_change']=round(median(r['decode_change_ms'] for r in ps),2)
            table.append(entry)
    return table

def save(rows):
    pairs=paired(rows)
    table=summarize(rows,pairs)
    for name,data in [('summary',table),('answers',rows),('pairs',pairs)]:
        with (root/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    (root/'rows.json').write_text(json.dumps(rows,allow_nan=False))
    (root/'environment.json').write_text(json.dumps(dict(model='Qwen3-4B',device=device,
        torch=torch.__version__,transformers=transformers.__version__,thinking=False,
        complete=len(rows)==400,source='E4.4 frozen four-chunk selections')))
    print('Saved',shutil.make_archive(str(root.parent/'e45-results'),'zip',root),flush=True)
    return table


# %%
import pandas as pd
from IPython.display import display
rows=[]
for split in ('original','fresh'):
    for i in range(50):
        rows.extend(evaluate(split,i))
        if i==0 or (i+1)%5==0:
            print(split,i+1,'of 50 | total responses',len(rows),flush=True)
            summary=save(rows)
    display(pd.DataFrame([s for s in summary if s['split']==split]))
assert len(rows)==400
print('Completed 400 responses. Download /kaggle/working/e45-results.zip')

# %%
summary_df=pd.DataFrame(summary)
display(summary_df[['split','method','n','baseline_exact32_pct','pinned_exact32_pct','exact_delta_pp','exact_wins','exact_losses',
                    'baseline_value32_pct','pinned_value32_pct','value_delta_pp','value_wins','value_losses']])
display(summary_df[['split','method','baseline_differences','changed_outputs','baseline_median_ms','pinned_median_ms',
                    'median_paired_ms_change','baseline_mean_tokens','pinned_mean_tokens','pinned_extra_kv_bytes']])
pairs_df=pd.DataFrame(paired(rows))
if not pairs_df.baseline_matches_e44.all(): print('Review baseline differences from E4.4 in pairs.csv.')
if not pairs_df.loc[pairs_df.method=='hybrid','same_tokens'].all(): print('Warning: hybrid control outputs changed.')
print('Examples and any factual losses')
examples=pd.concat([pairs_df[pairs_df.id.isin(['custom-0-0','custom-0-53'])],pairs_df[pairs_df.value_change<0].head(8)])
with pd.option_context('display.max_colwidth',150):
    display(examples[['question','gold','method','baseline','pinned','exact_change','value_change']])