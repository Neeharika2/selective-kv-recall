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
tmp=Path(tempfile.mkdtemp()); root=tmp/'test6'; root.mkdir()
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
cells=[c.source for c in nbformat.read(Path(__file__).resolve().parent/'kaggle/Test6.ipynb',4).cells if c.cell_type=='code']
for i in range(1,7): exec(cells[i])          # the exact cells that ship
part=sys.argv[1]; CAP=6
def cut(c,k): return dict(c,history=c['history'][:c['ends'][k]],ends=c['ends'][:k+1])
if part=='cache':
    CUTS=1; SAMPLE=dict(old=1,never=0,trick=1,recent=0); c=cut(chats[2],130); r=run6([c])[0]; ids,ms=moments(c); x=ms[0]; n,m,s=x['n'],x['m'],x['s']
    q=next(q for g,q in x['qs'] if q['id']==r['id']); prompt=encode(PROMPTS['short'].format(q['question'])+suffix); full=prefill(ids[:n]); ch=sorted(r['chunks'])
    lean=lambda cache,p,at:forward(torch.tensor([p]),cache,at)[0].log_softmax(-1)[UNKNOWN].logsumexp(0).item()
    near=lambda a,b:abs(a-b)<1e-4
    assert near(r['none_unknown_lean'],lean(view(full,positions([],s,m,n)),prompt,n)) and near(r['kv_unknown_lean'],lean(view(full,positions(ch,s,m,n)),prompt,n)) and near(r['full_unknown_lean'],lean(view(full),prompt,n)); print('1 none, recalled and full views are correct OK')
    whole=ids[:s]+pasted(ch,ids,s)+encode(RECENT)+ids[s+m*C:n]+prompt; assert near(r['rag_unknown_lean'],lean(DynamicCache(config=text_config),whole,0)); print('2 RAG equals one plain prompt OK')
    p=encode(CHECK.format(q['question'],r['kv_answer'])+suffix); lp=forward(torch.tensor([p]),view(full,positions(ch,s,m,n)),n)[0].log_softmax(-1); want=(lp[YES].logsumexp(0)-lp[NO].logsumexp(0)).item()
    assert r['kv_check'] is None and refused(r['kv_answer']) or near(r['kv_check'],want); assert len(set(YES+NO+UNKNOWN))==6; print('3 support check sees exactly the recalled chat OK')
if part=='rule':
    def world(old_ok=.5,trick_wrong=.9,sep=4.,ask=.95,seed=0):
        g=random.Random(seed); rows=[]
        for c in range(5):
            for n in range(12):
                for t,k in dict(old=5,recent=3,never=2,trick=5).items():
                    for _ in range(k):
                        known=t in('old','recent'); r=dict(chat=str(c),n=n,group=t)
                        for s_ in ('none','kv','rag','full'):
                            say=(g.random()<(ask if t!='recent' else .05)) if s_=='none' else g.random()>(old_ok if known else trick_wrong)
                            good=float((not say) if known else say)
                            r.update({s_+'_answer':'unknown' if say else 'x',s_+'_score':good,s_+'_ms':100.,s_+'_unknown_lean':g.gauss(0,1),s_+'_check':None if say else g.gauss(sep if known else 0,1),s_+'_check_ms':50.})
                        rows.append(r)
        p=policies(rows); t=table6(rows,p); return rows,p,verdict6(t,compare6(rows,p,800))
    rows,p,v=world(); i=next(i for i,r in enumerate(rows) if refused(r['none_answer']) and not refused(r['kv_answer'])); j=next(i for i,r in enumerate(rows) if not refused(r['none_answer']))
    assert p['two steps'][i][1:]==(1,250.) and p['step 1 only'][i]==(rows[i]['kv_score'],1,200.) and p['step 1 only'][j]==(rows[j]['none_score'],0,100.) and p['always recall'][i]==(rows[i]['kv_score'],1,100.); print('4 each policy does what it says OK')
    a=limits(rows,'kv','check'); changed=[dict(r,kv_check=None if r['kv_check'] is None else -r['kv_check']) if r['chat']=='0' else r for r in rows]; assert limits(changed,'kv','check')['0']==a['0']; print('5 a chat never sets its own limit OK')
    got=[v['decision'],world(sep=1.2)[2]['decision'],world(sep=0.,trick_wrong=.05)[2]['decision']]; assert 'WORKS' in got[0] and 'TRADE' in got[1] and 'NOT HELP' in got[2],got; print('6 decision rule OK')
if part=='run':
    CUTS=1; SAMPLE=dict(old=2,never=1,trick=1,recent=1); rows=run6([cut(c,130) for c in chats],save6); pol=policies(rows); t=table6(rows,pol); save6(rows,dict(summary=t,comparisons=compare6(rows,pol,100)))
    verdict6(t,compare6(rows,pol,100)); assert {r['group'] for r in rows}==set(GROUPS) and (tmp/'test6.zip').exists() and all(np.isfinite(r['kv_ms']) for r in rows); print('7 end-to-end OK',len(rows))
shutil.rmtree(tmp)
