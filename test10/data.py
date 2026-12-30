"""Test 9's chats and questions, its answers for a repeat check, and ordinary public-domain books to learn the compression from."""
import importlib.util,json,re
from pathlib import Path
here=Path(__file__).resolve().parent; root=here.parent
s=importlib.util.spec_from_file_location('d9',root/'test9/data.py'); d=importlib.util.module_from_spec(s); s.loader.exec_module(d)
items=d.items
def earlier(): return {f"{r['id']}|{r['chats_joined']}":r['answer'] for k in ('gpu0','gpu1') for r in json.loads((root/f'runs/test9-manual/{k}.json').read_text())['rows'] if r['condition']=='ours'}
def books(): return (root/'test8/calibration.txt').read_text()+'\n\n'+(here/'books.txt').read_text()
