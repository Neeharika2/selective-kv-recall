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
tmp=Path(tempfile.mkdtemp()); root=tmp/'test8'; root.mkdir()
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
cells=[c.source for c in nbformat.read(Path(__file__).resolve().parent/'kaggle/Test8.ipynb',4).cells if c.cell_type=='code']
for i in (1,2,3,4,5,7): exec(cells[i])          # the exact cells that ship, except model loading (0) and the search model (6)
part=sys.argv[1]; CAP=6; BLOCK=700; BIG=600
def embed(texts):                               # stand-in for the search model: hashed words
    v=np.zeros((len(texts),256))
    for a,t_ in enumerate(texts):
        for w in re.findall('[a-z]+',t_.lower().split('document:')[-1]): v[a,int(hashlib.md5(w.encode()).hexdigest(),16)%256]+=1
    return v/np.linalg.norm(v,axis=1,keepdims=True)
it=items[-1]; ids=layout(it['history'])[0][:2000]; n=len(ids); s=layout(it['history'])[2]; near=lambda a,b,e=2e-5:float((a-b).abs().max())<e
prompt=encode('What did they talk about?'+suffix); out=lambda c,p,valid=None:(STATE.update(valid=valid),forward(torch.tensor([p]),c,n),STATE.update(valid=None))[1]
if part=='attention':
    full=prefill(ids); g=torch.Generator().manual_seed(1); allon={i:torch.ones(H,n,dtype=torch.bool) for i in ATT}
    assert near(out(view(full),prompt),out(view(full),prompt,allon)); print('1 new attention equals normal attention when everything is kept OK')
    PIECE=10**9; big=prefill(ids); a_=out(view(big),prompt); PIECE=PLAIN=37; bits=prefill(ids); assert near(a_,out(view(bits),prompt)) and all(near(big.layers[i].keys,bits.layers[i].keys) for i in ATT)
    PIECE=10**9; w1=layer_budgets(novel[:9000])[1]; PIECE=37; w2=layer_budgets(novel[:9000])[1]; assert np.allclose(w1,w2,atol=1e-5); PIECE,PLAIN=256,1024; print('1b calculating in pieces gives the same result OK')
    sc={i:torch.rand(H,n,generator=g) for i in ATT}; small,valid=keep_best(full,None,sc,[100+20*a for a in range(len(ATT))])
    hidden={i:torch.zeros(H,n,dtype=torch.bool) for i in ATT}
    for a,i in enumerate(ATT): k=(100+20*a)*H; hidden[i].view(-1)[sc[i].flatten().topk(k).indices]=True; assert int(valid[i].sum())==k and len(set(valid[i].sum(1).tolist()))>1
    assert near(out(view(small),prompt,valid),out(view(full),prompt,hidden)) and not near(out(view(small),prompt,valid),out(view(full),prompt)); print('2 removing tokens per head equals hiding them, and it matters OK')
    one=reply(view(full),prompt,n)['answer']; assert solve(full,allon,prompt,n)['answer']==one; z=moved(moved(small,'cpu'),device); assert torch.equal(out(view(z),prompt,valid),out(view(small),prompt,valid)); print('3 moving a cache changes nothing, and word-by-word answering works with kept tokens OK')
    cap={}; keepf=mu.ALL_ATTENTION_FUNCTIONS['sdpa']
    def spy(m,q,k,v,mask,**kw): cap[m.layer_idx]=(q[0].float(),k[0].float(),m.scaling); return keepf(m,q,k,v,mask,**kw)
    mu.ALL_ATTENTION_FUNCTIONS['sdpa']=spy; tape=run(prompt,view(full),n,tape=True); mu.ALL_ATTENTION_FUNCTIONS['sdpa']=keepf
    q,k,sc_=cap[ATT[0]]; hand=torch.stack([torch.stack([(q[h*(Q//H)+z]@k[h,:n].T*sc_).softmax(-1).amax(0) for z in range(Q//H)]).amax(0) for h in range(H)]); assert near(hand,tape[ATT[0]]); print('4 token importance equals a direct calculation OK')
if part=='read':
    full=prefill(ids); a=our_read(ids,s,10**6)
    assert all(near(a.layers[i].keys,full.layers[i].keys) for i in ATT) and near(out(view(a),prompt),out(view(full),prompt)); b=our_read(ids,s,300)
    assert all(b.layers[i].keys.size(2)==n for i in ATT) and near(b.layers[ATT[0]].keys[:,:,:300],full.layers[ATT[0]].keys[:,:,:300]); print('5 block reading with enough room equals normal reading, and stores every token OK')
    guide=encode(GUIDE+suffix+'Jon said, "hello"'); budget=[300]*len(ATT); c,v=epi_read(ids,guide,[10**6]*len(ATT)); assert near(out(view(c),prompt,v),out(view(full),prompt),1e-4)
    c,v=epi_read(ids,guide,budget); assert all(int(v[i].sum())==300*H for i in ATT); print('6 EpiCache with enough room equals the full chat, and otherwise keeps exactly its budget OK')
    centres,guides=topics(it,embed); assert len(guides)==4 and all(tok.decode(x).startswith(GUIDE) and 20<=tok.decode(x).count(' said, "')<=32 for x in guides); print('7 topics and guide prompts OK')
if part=='run':
    novel=novel[:9000]; w,al=layer_budgets(novel); WEIGHTS=w; assert abs(w.mean()-1)<1e-9 and w.min()>0
    def small(it): return dict(it,history=it['history'][:12000],turns=it['turns'][:60],dates=[d for d in it['dates'] if d[1]<12000],qs=[dict(q,spans=[[1500,1600]]) for q in it['qs'][:2]+[q for q in it['qs'] if q['category']==5][:1]])
    rows,info=run8([small(items[0]),small(items[-1])],earlier,embed,w,save8); same_as_test7(rows,earlier); sz=lambda c:mean(r['visible_kv_mib'] for r in rows if r['condition']==c)
    assert len(rows)==2*3*9 and abs(sz('ours')/sz('epi_full')-1)<.03 and abs(sz('epi_block')/sz('epi_full')-1)<.01; t=table8(rows); c=compare8(rows,100); verdict8(c); save8(rows,info,dict(summary=t,comparisons=c)); assert (tmp/'test8.zip').exists(); print('8 end-to-end OK, same memory',round(sz('ours'),3),round(sz('epi_full'),3))
    mk=lambda p,q:[dict(chats='all',comparison=f'{a} - {b}',points=1,low=lo,high=lo+2) for (a,b),lo in zip(PAIRS,[p,q]+[0]*8)]
    assert [verdict8(mk(*z))['decision'][:4] for z in ((1,1),(1,-1),(-3,-3),(-1,-1))]==['OURS','MIXE','EPIC','NO C']; print('9 decision rule OK')
shutil.rmtree(tmp)
