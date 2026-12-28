from pathlib import Path
import nbformat as nb, json
base=Path(__file__).resolve().parent
dest=base/'kaggle'
meta=json.loads((base.parent/'e3/kaggle/kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-e31-query-relevance',title='KV E31 Query Relevance',code_file='E31.ipynb')
(dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
md=nb.v4.new_markdown_cell
code=nb.v4.new_code_cell
intro="""# E3.1 · Do different questions retrieve different memories?
Run all cells with **GPU T4 x2** and the attached Qwen2.5-0.5B-Instruct model. One GPU is used. Internet is unnecessary. The first cell checks CUDA before starting. After completion, download **e31-results.zip** from Output.

Three histories use different colour assignments and name orders (seeds 101, 202, 303). Each has 40 old-only questions, 30 recent-only, 20 asking for both and 10 copy controls. Compare methods on the same histories. Repeated names and templates make the 300 questions dependent.

**Primary comparison:** hit rate on the old evidence across 180 relevant questions and exact accuracy on 120 old-only prompts. Forced retrieval of four chunks isolates ranking. The full cache is retained for diagnostics. This experiment does not test a threshold, transfer speed or GPU memory savings."""
methods="""## Comparisons
| ID | Chunk representation and scoring |
|---|---|
| M1 / M2 | Mean key alone / mean plus three highest-norm keys, all prompt tokens |
| M5 / M7 | M2 / M1 using only the name tokens, or the requested word for controls |
| M8 | M1 with the last content token before punctuation and reply instructions |
| M9 | M7 with only the middle third of layers |
| M10 | M7 with the quarter of heads per layer most concentrated on a few old chunks, measured by lowest entropy |
| M11 | Cosine similarity of independently encoded chunks and question using mean-pooled middle-layer Qwen states |
| M12 | Equal-weight average of standardized M7 and M11 scores within each question |
| M6 / oracle | Every old key with resident-only / full-history queries |
| Controls | Most recent four, random four, no recall and full history |

The generator supplies name spans. No answer locations enter ranking. M11 is an exploratory embedding baseline using the same language model. Its extra encoding work is excluded from storage percentages. M6 and the oracle are expensive references. The fixed resident set follows the M2 budget.

**Reading the output.** Hit rate uses the chunk where the old record starts. Whole-record coverage counts all touched chunks. Mass is the proportion of removed full-attention weight selected. Label cost divides summary bytes by original chunk KV bytes. Distinct selections are reported per history. The two-colour prompt requests space-separated answers and allows 16 tokens. Exact scoring lowercases and strips trailing periods. Ordered-word scoring separately allows punctuation but keeps all words and their order."""
start="""import torch
if not torch.cuda.is_available():
    raise RuntimeError("Enable GPU T4 x2 under Settings > Accelerator, then restart and Run All.")
print("GPU",torch.cuda.get_device_name(0))"""
run="""reports=[]
for seed in SEEDS:
    reports.append(run(seed))
    print("Completed seed",seed,flush=True)"""
end="""import pandas as pd
from IPython.display import display
summary=summarize(reports,root)
archive=shutil.make_archive(str(root.parent/'e31-results'),'zip',root)
print('Download',archive)
df=pd.DataFrame(summary)
pooled=df[df.seed=='pooled']
print('Overall results across 300 questions')
display(pooled[pooled.group=='all'][['method','correct','exact_pct','hits','evidence_n','evidence_pct','whole_record_pct','mass_pct','label_pct','gains_vs_M2','losses_vs_M2']].round(3))
print('Exact accuracy by question type')
display(pooled.pivot(index='method',columns='group',values='exact_pct'))
print('Two-colour prompts, exact versus ordered words')
display(pooled[pooled.group=='both'][['method','exact_pct','ordered_words_pct']])
print('Evidence hit rate by history')
display(df[(df.seed!='pooled') & (df.group=='all')].pivot(index='method',columns='seed',values='evidence_pct'))
print('Examples from the first history')
examples=pd.read_csv(root/'examples.csv',keep_default_na=False)
display(examples[(examples.seed==SEEDS[0]) & (examples.question==reports[0]['rows'][0]['question'])][['question','gold','evidence','method','chunks','answer','correct']])"""
source=(base/'study.py').read_text().replace("root = Path(os.environ.get('E31_OUT','.'))","root = Path('/kaggle/working/e31-results')")
cells=[md(intro),code(start),md(methods),code(source),code((base/'summary.py').read_text()),md('## Run three histories\nEach seed saves its own JSON file. The last cell creates a ZIP with the individual answers and summary tables.'),code(run),code(end)]
book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
for cell in cells:
 if cell.cell_type=='code': compile(cell.source,'E31','exec')
nb.validate(book)
nb.write(book,dest/'E31.ipynb')
