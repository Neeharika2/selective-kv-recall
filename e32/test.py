import study as st
import torch,sys,json
from pathlib import Path
torch.manual_seed(7)
for dtype in (torch.float16,torch.float32):
    x=torch.randn(2,9,64,64,dtype=dtype)
    x[0,0,0]=0
    for bits in (4,8):
        z=st.pack(x,bits)
        assert z[0].nbytes==x.numel()*bits//8
        y=st.unpack(z)
        assert y.shape==x.shape and torch.isfinite(y).all()
        assert ((x.float()-y).abs()<=z[1].float()*0.51+1e-6).all()
    b=st.build([(x.flatten(1,2).unsqueeze(0),None)]*24,8)
    q=torch.rand(2,7,5,64)
    v=torch.rand(2,65,64)
    scores=st.layer_scores(q,v,b[0],[1],False)
    assert all(s.isfinite().all() for s in scores.values())
    ids=torch.arange(8)
    reranked=st.rerank([(q,v)],b[:1],ids)
    torch.testing.assert_close(reranked,scores['M6'])
    print('Passed quantization and exact rerank tests',dtype)
cache=torch.load(sys.argv[1],map_location='cpu',weights_only=True)
st.prefill=lambda h:cache
r=st.run(101,smoke=True)
print(r['storage'])
