"""Test 8B's 177 questions. Longer chats are made by letting other development chats follow the one we ask about."""
import importlib.util,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
s=importlib.util.spec_from_file_location('d8b',root/'test8b/data.py'); d=importlib.util.module_from_spec(s); s.loader.exec_module(d)
def items():
    out=[]
    for it in d.items():
        h=len(d.HEAD); assert it['history'].startswith(d.HEAD)
        out.append(dict(id=it['id'],body=it['history'][h:],dates=[[a-h,b-h] for a,b in it['dates']],qs=it['qs']))
    assert [x['id'] for x in out]==['conv-30','conv-44','conv-42','conv-48','conv-49']      # the five unseen chats are never used
    return dict(head=d.HEAD,chats=out)
def earlier():
    return {r['id']:r['answer'] for r in json.loads((root/'runs/test8b-manual/qwen35.json').read_text()) if r['condition']=='full'}
