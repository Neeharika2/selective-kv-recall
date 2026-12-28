from pathlib import Path
import json,nbformat as nb
base=Path(__file__).resolve().parent
dest=base/'kaggle'
meta=json.loads((base.parent/'t4-notebook/kernel-metadata.json').read_text())
meta.update(id='neeharika1220/kv-e3-chunk-selection',title='KV E3 Chunk Selection',code_file='E3.ipynb')
(dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
study=(base/'study.py').read_text()
summary=(base/'summary.py').read_text().split("if __name__")[0]
intro="""# E3 · Which four chunks should we restore?
The first run repeats the ten colour questions. The second uses a separate history and 100 questions. All methods see the same retained tokens. The gate is disabled to isolate ranking. This comparison keeps a full reference cache for diagnostics and measures retrieval quality only.

Attach Qwen2.5 0.5B Instruct from Kaggle Models, select a GPU and run all cells. The notebook can also run on CPU. Check the printed device before comparing results.

- **M1–M4** use mean alone, mean plus three or seven high-norm keys, and mean plus three random keys.
- **M5** uses M2 labels and scores only name tokens, or the requested word on copy controls. This uses the synthetic question template.
- **M6** reads exact old keys with resident-only queries. The attention oracle also uses full-history queries. Both are diagnostics.
- Each answer is decoded greedily. Identical retrieval sets for the same question share a decode.
"""
end="""## Read the results
Accuracy is exact match after lowercasing and stripping terminal periods. Evidence hit rate counts the chunk where the old fact begins, for the 60 questions that require old information. The CSV also reports coverage of all chunks touched by that record. Mass is the fraction of removed full-attention weight covered by the selection. Cost is representative key bytes divided by original KV bytes. Results for the two histories are separate."""
cells=[nb.v4.new_markdown_cell(intro),nb.v4.new_code_cell(study),nb.v4.new_markdown_cell(end),
       nb.v4.new_code_cell(summary+'\ncomparison = summarize_e3(root)\n'),
       nb.v4.new_code_cell("import pandas as pd\ndf=pd.DataFrame(comparison)\ndisplay(df[df.group=='all'])\ndisplay(df[df.dataset=='mixed'].pivot(index='method',columns='group',values='accuracy_pct'))")]
book=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
for c in cells:
    if c.cell_type=='code': compile(c.source,'E3','exec')
nb.validate(book)
nb.write(book,dest/'E3.ipynb')
