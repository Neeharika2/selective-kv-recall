items,novel=json.load(open('data.json')); texts=json.load(open('texts.json')); vectors=np.load('vectors.npy'); place={t:i for i,t in enumerate(texts)}
embed=lambda t:vectors[[place[x] for x in t]]
WEIGHTS,alike=layer_budgets(novel); print(KIND,'share of memory per attention layer',np.round(WEIGHTS,2).tolist(),flush=True)
def keep(rows): (root/f'{KIND}.json').write_text(json.dumps(rows,ensure_ascii=False))
rows=run_b(items,embed,WEIGHTS,keep)
(root/f'{KIND}-info.json').write_text(json.dumps(dict(model=NAME,revision=REVISION,dtype=str(model.dtype),torch=torch.__version__,transformers=transformers.__version__,layer_weights=[round(float(x),3) for x in WEIGHTS])))
print(KIND,'done',flush=True)
