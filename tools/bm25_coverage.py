"""Post-hoc retrieval check on E4.4 synthetic histories. No inference or tuning."""
import csv, json, math, os, re, sys
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
from e4.data import custom
from e43 import labels
labels.custom=custom
tok=AutoTokenizer.from_pretrained(os.environ['QWEN3_TOKENIZER'],local_files_only=True)
def words(s):
    return re.findall('[a-z0-9]+',s.casefold())
def top4(texts,query):
    # Equal 64-token chunks. Word lengths can differ. Lower IDs break ties.
    docs=[Counter(words(t)) for t in texts]
    df=Counter(w for d in docs for w in d)
    n=len(docs)
    avg=sum(sum(d.values()) for d in docs)/n
    def score(d):
        norm=1.2*(.25+.75*sum(d.values())/avg)
        return sum(math.log1p((n-df[w]+.5)/(df[w]+.5))*d[w]*2.2/(d[w]+norm)
                   for w in sorted(set(words(query))))
    scores=list(map(score,docs))
    return sorted(range(n),key=lambda i:(-scores[i],i))[:4]
rows=json.loads((base/'results/e44/rows.json').read_text())
out=[]
for r in rows:
    if r['method']!='M2':continue
    i=int(r['id'].split('-')[-1])%50
    rec=labels.sample(r['split'],i)
    assert rec['qs'][0]['question']==r['question']
    tokens=tok.encode(rec['history'],add_special_tokens=False)
    assert len(tokens)==r['n']
    chunks=tok.batch_decode([tokens[4+64*j:4+64*(j+1)] for j in range(r['off'])])
    chosen=top4(chunks,r['question'])
    out.append(dict(split=r['split'],id=r['id'],chosen=chosen,evidence=r['evidence'],
                    hit=int(r['evidence'][0] in chosen),covered=int(set(r['evidence'])<=set(chosen))))
assert len(out)==100
with (base/'results/bm25_coverage.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
for split in ('original','fresh'):
    print(split,{k:sum(r[k] for r in out if r['split']==split) for k in ['hit','covered']})
