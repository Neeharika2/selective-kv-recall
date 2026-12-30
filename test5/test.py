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
tmp=Path(tempfile.mkdtemp()); root=tmp/'test5'; root.mkdir()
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
cells=[c.source for c in nbformat.read(Path(__file__).resolve().parent/'kaggle/Test5.ipynb',4).cells if c.cell_type=='code']
for i in (1,2,3,4,5): exec(cells[i])          # the exact cells that ship
part=sys.argv[1]
if part=='cache':
    chat=chats[2]; ids,ms=moments(chat); x=ms[0]; n,m,s=x['n'],x['m'],x['s']
    for g,q in x['qs']:
        edge=tok.decode(ids[:s+m*C]); seen=tok.decode(ids[:n]); fact=chat['history'][q['first']:q['last']]
        assert dict(old=fact in edge,recent=fact in seen and fact not in edge,never=fact not in seen,trick=fact in edge)[g],g
    print('1 question groups match the text really removed or kept OK')
    whole=prefill(ids[:n]); step,pos=DynamicCache(config=text_config),0
    for part_ in torch.tensor([ids[:n]]).split(700,1): forward(part_,step,pos); pos+=part_.size(1)
    prompt,at=ask('Where does Jon work?'); assert tok.decode(prompt[at[0]:at[1]])==' Where does Jon work?' and tok.decode(prompt)==PROMPTS['short'].format('Where does Jon work?')+suffix
    kept=view(whole,positions([],s,m,n)); a=read(fork(kept),prompt,n,at); b=read(fork(view(step,positions([],s,m,n))),prompt,n,at); c=read(fork(kept),prompt,n,at)
    assert np.abs(a['summary']-b['summary']).max()<1e-4*np.abs(a['summary']).max() and np.array_equal(a['summary'],c['summary']); print('2 reading in steps gives the same signals, and questions do not affect each other OK')
    other=view(prefill(ids[500:1500])); d=read(fork(kept,other),prompt,n,at); assert not np.array_equal(a['summary'],d['summary'])
    f=fork(kept,other); assert all(torch.equal(f.layers[i].keys,kept.layers[i].keys) for i in ATT) and all(torch.equal(f.layers[i].conv_states[0],kept.layers[i].conv_states[0]) for i in LIN)
    assert all(torch.equal(f.layers[i].recurrent_states[0],other.layers[i].recurrent_states[0]) and not torch.equal(f.layers[i].recurrent_states[0],kept.layers[i].recurrent_states[0]) for i in LIN)
    big=view(other); [big.layers[i].recurrent_states[0].mul_(1e6) for i in LIN]; short=prompt[-3:]   # random weights also forget it within a few tokens
    x_,y_=read(fork(kept),short,n,(0,2))['summary'],read(fork(kept,big),short,n,(0,2))['summary']; assert np.abs(x_-y_).max()>.05*np.abs(x_).max(),(np.abs(x_-y_).max(),np.abs(x_).max())
    print('3 swapping changes only the running summary OK')
if part=='rule':
    rng=np.random.default_rng(0); rows=[dict(chat=str(c),n=k,group=g,id=f'{c}{k}{g}{j}',category='x',question='q',search=[0.]*8) for c in range(5) for k in range(12) for g in GROUPS for j in range(6)]
    y=np.array([r['group']=='old' for r in rows],float); trick=np.array([r['group'] in('old','trick') for r in rows],float)
    noise=lambda d=6:rng.normal(size=(len(rows),d)); good=noise(3000)+1.*y[:,None]*(np.arange(3000)<60)
    flat=auc3(crossfit(noise(3000),rows),rows); assert all(.4<v<.6 for v in flat),flat; assert min(auc3(crossfit(good,rows),rows))>.75
    length=np.array([[r['n']] for r in rows],float); assert np.allclose(auc3(length[:,0],rows),.5); print('4 noise and chat length score as guessing, a real signal is found OK')
    def world(summary,search,conf): 
        s={k:noise(1)[:,0] for k in RIVALS+['summary, other chat','search and confidence','search and summary']}; s.update(summary=summary+noise(1)[:,0],search=search+noise(1)[:,0],confidence=conf+noise(1)[:,0]); t=table5(rows,s); return verdict5(t,compare5(rows,s))['decision']
    assert 'WORKS' in world(2*y,0,0) and 'TRICK' in world(y*1.,3*trick,0) and 'SIMPLER' in world(0,2*y,0).upper() and 'NO USEFUL' in world(0,0,0); print('5 decision rule OK')
if part=='run':
    CUTS=2; SAMPLE=dict(old=2,never=2,trick=2,recent=2)
    def cut(c,k):
        e=c['ends'][k]; return dict(c,history=c['history'][:e],ends=c['ends'][:k+1])
    small=[cut(c,130) for c in chats]; t=time.time(); rows,sig=run5(small); save_signals(rows,sig)
    scores=signals(rows,sig); table=table5(rows,scores); compared=compare5(rows,scores,200); save5(rows,scores,table,compared,verdict5(table,compared))
    assert len(rows)==len(sig['question'])>=20 and set(r['group'] for r in rows)==set(GROUPS) and (tmp/'test5.zip').exists(); print('6 end-to-end OK',len(rows))
shutil.rmtree(tmp)
