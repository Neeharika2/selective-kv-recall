"""Generate a compact, offline view of the CPU comparison."""
import csv,json,html
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'results'/'e3'
rows=list(csv.DictReader((root/'comparison.csv').open()))
results={(r['dataset'],r['group'],r['method']):r for r in rows}
names={'M1':'Mean key','M2':'Mean + 3 high-norm keys','M3':'Mean + 7 high-norm keys','M4':'Mean + 3 random keys','M5':'Name tokens + M2 labels','M6':'All keys, resident queries','oracle':'Full-attention oracle','random':'Random chunks','recent':'Recent chunks','never':'No recall','full':'Full history'}
page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>E3 | KV recall</title>
<style>
body{max-width:1100px;margin:4% auto;padding:0 3%;color:#162b40;font:16px/1.5 system-ui}small{font-weight:bold;letter-spacing:1.2px;color:#12665d}
h1{font-size:clamp(25px,4vw,43px);line-height:1.1;margin:.5em 0}h2{margin:1.5em 0 .4em}p{max-width:850px}
section{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}
td,th{padding:8px 10px;border-bottom:1px solid #dce3eb;text-align:right}td:first-child,th:first-child{text-align:left}
th{background:#20394a;color:white}tr.sel{background:#e2f5f1}tr.ref{border-top:2px solid #8a9aa8}
select{font:inherit;padding:7px;max-width:100%;margin-bottom:12px}b{color:#12665d}
@media print{body{margin:0}section{overflow:visible}table{font-size:11px}#example{break-before:page}}
</style>
<small>E3 &nbsp; / &nbsp; SELECTIVE KV RECALL &nbsp; / &nbsp; CPU · FP32</small>
<h1>Which four chunks should we restore?</h1>
<p>Qwen2.5-0.5B-Instruct answered 100 questions about one synthetic history. The original label method (M2) selected one set across all 100 questions. Name-focused scoring (M5) selected 30 different sets. Both store four keys per chunk.</p>
<h2>How often did each method work?</h2>
<p>Counts show correct answers. Evidence hits count the 60 questions that need an old record. Mass is the average share of removed attention covered by the four selected chunks across all 100 questions.</p>
<section><table><thead><tr><th>Method</th><th>Hits /60</th><th>Old /40</th><th>Recent /30</th><th>Both /20</th><th>Copy /10</th><th>Total /100</th><th>Mass</th><th>Pilot /10</th></tr></thead><tbody>"""
for tag,label in names.items():
    d=results['mixed','all',tag]
    vals=[d['hit_count'] or '—']+[results['mixed',g,tag]['correct'] for g in ['old','resident','both','independent','all']]+[d['mass_pct']+'%' if d['mass_pct'] else '—',results['pilot','all',tag]['correct']]
    cls='sel' if tag in ['M2','M5'] else ('ref' if tag in ['M6','random','never'] else '')
    page+=f'<tr class="{cls}"><td>{tag+" · " if tag.startswith("M") else ""}{label}</td>'+''.join('<td>'+v+'</td>' for v in vals)+'</tr>'
page+='''</tbody></table></section><p>The pilot repeats the original ten questions on a different history. M6 and the oracle access every removed key. The oracle also uses full-history queries. All retrieval methods force recall. The results measure selection quality, with no threshold or GPU timing.</p>
<div id="example"><h2>Inspect a question</h2>
<select aria-label="Example question" id="q"></select><p id="truth"></p>
<section><table><thead><tr><th>Method</th><th>Chunks selected</th><th>Model answer</th><th>Correct?</th></tr></thead><tbody id="out"></tbody></table></section></div>
<script>const data='''+json.dumps(json.loads((root/'mixed.json').read_text())['rows']).replace('<','\\u003c')+';const names='+json.dumps(names)+''';
const q=document.querySelector('#q');
data.forEach((r,i)=>q.add(new Option((i+1)+' · '+r.question,i)));
function render(){
 const row=data[q.value], out=document.querySelector('#out');
 document.querySelector('#truth').textContent='Expected answer — '+row.gold+'  |  Old evidence chunks — '+(row.evidence.join(', ')||'none required');
 out.replaceChildren();
 for(let [tag,label] of Object.entries(names)){
 const m=row.methods[tag],tr=out.insertRow();
 const chunks=tag==='full'?'All':tag==='never'?'None':m.top.join(', ');
 for(const value of [label,chunks,m.answer||'(empty)',m.answer===row.gold?'Yes':'No'])tr.insertCell().textContent=value;
 if(['M2','M5'].includes(tag))tr.className='sel';
 }}
q.value=5;q.onchange=render;render();
</script></html>'''
(root/'comparison.html').write_text(page)
