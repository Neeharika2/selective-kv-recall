"""Test 5's chats and questions with the expected answers added."""
import importlib.util,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location('d5',root/'test5/data.py'); d=importlib.util.module_from_spec(s); s.loader.exec_module(d)
def chats():
    raw={x['sample_id']:x['qa'] for x in json.loads((root/'data/locomo10.json').read_text())}; out=d.chats()
    for c in out:
        for q in c['qs']:
            r=raw[c['id']][int(q['id'].rsplit('-',1)[1])]; assert r['question']==q['question']
            q['gold']='unknown' if q['category']==5 else str(r['answer'])
    return out
