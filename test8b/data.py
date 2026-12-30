"""177 of Test 8's answerable questions, with chats and questions written exactly as in the EpiCache code."""
import importlib.util,json,random
from pathlib import Path
root=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location('d8',root/'test8/data.py'); d=importlib.util.module_from_spec(s); s.loader.exec_module(d)
HEAD='<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n'
START='Below is a conversation between two people: {} and {}. The conversation takes place over multiple days and the date of each conversation is written at the beginning of the conversation.\n\n'
ASK='\nBased on the above conversations, write a short answer for the following question in a few words. Do not write complete and lengthy sentences. Answer with exact words from the conversations whenever possible.\n\nQuestion: {}\n'
def items():
    raw={x['sample_id']:x['conversation'] for x in json.loads((root/'data/locomo10.json').read_text())}; out=[]
    good={r['id'] for r in json.loads((root/'runs/test8-manual/rows.json').read_text()) if r['old_evidence'] and r['category']!='adversarial'}; assert len(good)==277
    for it in d.items():
        conv=raw[it['id']]; h=HEAD+START.format(conv['speaker_a'],conv['speaker_b']); dates,i=[],1
        while f'session_{i}' in conv:
            h+='\n'; line=f"DATE: {conv[f'session_{i}_date_time']}\n"; dates.append([len(h),len(h)+len(line)]); h+=line+'CONVERSATION:\n'
            for t in conv[f'session_{i}']:
                h+=f'{t["speaker"]} said, "{t["text"]}"\n'
                if 'blip_caption' in t: h+=f' and shared {t["blip_caption"]}.'
                h+='\n'
            i+=1
        qs=[q for q in it['qs'] if q['id'] in good]
        if it['part']=='new': qs=random.Random(8).sample(qs,50)
        for q in qs: q['prompt']=ASK.format(q['question']+(' Use DATE of CONVERSATION to answer with an approximate date.' if q['category']==2 else ''))
        out.append(dict(id=it['id'],part=it['part'],history=h,dates=dates,turns=it['turns'],qs=[{k:q[k] for k in ('id','category','question','gold','prompt')} for q in qs]))
    assert sum(len(x['qs']) for x in out)==177
    return out
