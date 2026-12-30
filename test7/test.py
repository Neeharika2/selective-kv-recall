"""CPU checks with tiny random weights. Confirms the cache surgery is exact. No benchmark scores."""
import copy,csv,json,os,random,re,shutil,sys,tempfile,time
from collections import Counter
from pathlib import Path
from statistics import mean
import torch,transformers
from transformers import AutoTokenizer,DynamicCache,Qwen3_5Config,Qwen3_5ForCausalLM,Qwen3_5ForConditionalGeneration
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'q35'))
torch.set_grad_enabled(False); torch.manual_seed(0); torch.set_num_threads(4)
here=Path(__file__).resolve().parents[1]/'q35'; device='cpu'; REVISION='test'
tmp=Path(tempfile.mkdtemp()); root=tmp/'test7'; root.mkdir()
tok=AutoTokenizer.from_pretrained(os.environ['QWEN35_TOKENIZER'])
cfg=json.loads((Path(os.environ['QWEN35_TOKENIZER'])/'config.json').read_text())
cfg['text_config'].update(hidden_size=32,intermediate_size=64,num_hidden_layers=8,layer_types=cfg['text_config']['layer_types'][:8],
    num_attention_heads=4,num_key_value_heads=2,head_dim=16,linear_key_head_dim=8,linear_value_head_dim=8,
    linear_num_key_heads=2,linear_num_value_heads=4,dtype='float32')
cfg['vision_config'].update(depth=1,hidden_size=32,intermediate_size=64,num_heads=2,out_hidden_size=32)
whole=Qwen3_5ForConditionalGeneration(Qwen3_5Config(**cfg)).eval().float()
whole.save_pretrained(tmp/'m')
model,info=Qwen3_5ForCausalLM.from_pretrained(tmp/'m',dtype=torch.float32,attn_implementation='sdpa',output_loading_info=True)
assert not info['missing_keys'],info['missing_keys']
model=model.eval(); text_config=model.config
import nbformat
cells=[c.source for c in nbformat.read(Path(__file__).resolve().parent/'kaggle/Test7.ipynb',4).cells if c.cell_type=='code']
for i in range(1,7): exec(cells[i])          # the exact cells that ship
part=sys.argv[1]; CAP=6
if part=='search':
    import pickle
    for it in items:
        ids,off,s,m=layout(it['history']); f=better_index(it['history'],off,s,m,chunk_dates(it['dates'],off,s,m,it['history'])); a=[]
        for q in it['qs']:
            ev=set(evidence_chunks(q['spans'],off,s,m)); assert ev or it['part']=='earlier'
            if q['category']!=5 and ev: a.append([ev<=set(f(q['question'],k)) for k in (4,8)])
        print(it['id'],len(a),'all found % at 4, 8:',np.round(100*np.mean(a,0))); assert np.mean(a,0)[1]>.45
    print('1 improved search finds the chunks as in the local check OK')
def small(k=130):
    out=[]
    for it in items[-3:]:
        h=it['history'][:9000]; qs=[dict(q,spans=[[1500,1600]]) for q in it['qs'][:2]+[q for q in it['qs'] if q['category']==5][:1]]; out.append(dict(it,history=h,qs=qs,dates=[d for d in it['dates'] if d[1]<9000]))
    return out
if part=='run':
    it=small()[1]; rows=run7([it]); ids,off,s,m=layout(it['history']); full=prefill(ids); by={r['condition']:r for r in rows if r['id']==it['qs'][0]['id']}
    p=encode(PROMPTS['short'].format(it['qs'][0]['question'])+suffix); assert by['full']['answer']==decode(view(full),p,len(ids),6)[0] and by['now4']['answer']==decode(view(full,positions(by['now4']['chunks'],s,m,len(ids))),p,len(ids),6)[0]
    size=lambda c:by[c]['visible_kv_mib']; assert size('new4')==size('now4')<size('new8')<size('new8_date')<size('new16_date')<size('full') and size('now4_random4')==size('new8'); print('2 each condition shows the right amount of chat OK')
    a,b=it['dates'][0]; assert '20' in it['history'][a:b] and chunk_dates(it['dates'],off,s,m,it['history'])[0]==it['history'][a:b].strip(); print('3 dates belong to the right chunks OK')
    rows=run7(small(),save7); t=table7(rows); c=compare7(rows,100); verdict7(t,c); save7(rows,dict(summary=t,comparisons=c)); assert len(rows)==3*3*len(CONDITIONS) and (tmp/'test7.zip').exists(); print('4 end-to-end OK',len(rows))
if part=='rule':
    def world(new,rand,trick):
        g=random.Random(1); rows=[]
        for i in range(260):
            adv=i>=200
            for c in CONDITIONS:
                p=(trick if c=='new8_date' else .6) if adv else dict(new8_date=new,now4_random4=rand,full=.6).get(c,.35)
                rows.append(dict(part='new',id=str(i),category='adversarial' if adv else 'single-hop',condition=c,score=float(g.random()<p),old_evidence=True,all_found=1.,visible_kv_mib=1.,ms=1.))
        return verdict7(table7(rows),compare7(rows,800))['decision']
    got=[world(.6,.35,.6),world(.6,.6,.6),world(.6,.35,.2),world(.33,.35,.6)]; assert 'WORKS' in got[0] and 'PARTLY' in got[1] and 'PARTLY' in got[2] and 'NOT IMPROVE' in got[3],got; print('5 decision rule OK')
shutil.rmtree(tmp)
