data,earlier=json.load(open('data.json'))
def claim(chat):
    """Two programs, one per GPU, share the chats. Each chat is taken once."""
    try: os.mkdir(f'taken-{chat}'); return True
    except FileExistsError: return False
def keep(rows,cells): (root/f'{KIND}.json').write_text(json.dumps(dict(rows=rows,cells=cells),ensure_ascii=False))
weights=used(); rows,cells=run9(data,earlier,claim,keep)
same=[r['answer']==earlier[r['id']] for r in rows if r['condition']=='full' and r['chats_joined']==1]
(root/f'{KIND}-info.json').write_text(json.dumps(dict(model=NAME,revision=REVISION,dtype=str(model.dtype),torch=torch.__version__,transformers=transformers.__version__,weights_mib=round(weights),same_as_test8b=[sum(same),len(same)])))
print(KIND,'done',flush=True)
