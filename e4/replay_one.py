"""Separate CPU replay of the saved example with an extended generation limit."""
from core import *
from data import custom
r=custom(0,0)
q=prepare(r['qs'][0])
print(q['question'],q['gold'],flush=True)
assert 'Sage Lake Park' in q['question'] and q['gold']=='ruby'
ids=encode("the badge color for sage lake park is")
print('Tokens in reported prefix',len(ids),flush=True)
cache=prefill(r['history'])
n=cache[0][0].size(2)
q['limit']=32
result=generate(cache,n,0,[q],[[]])[0]
print('CPU FP32',n,'tokens, full cache, 32-token limit:',repr(result),flush=True)
