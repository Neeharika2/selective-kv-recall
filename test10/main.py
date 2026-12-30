data,earlier,books=json.load(open('data.json'))
def claim(chat):
    """Two programs, one per GPU, share the chats. Each chat is taken once."""
    try: os.mkdir(f'taken-{chat}'); return True
    except FileExistsError: return False
def keep(rows,cells): (root/f'{KIND}.json').write_text(json.dumps(dict(rows=rows,cells=cells),ensure_ascii=False))
weights=used(); samples=book_samples(books); codecs={'4bit':Four(),'tc10':Transform(samples,10),'tc20':Transform(samples,20)}; count=len(samples); del samples
print(KIND,'learned from',count,'book tokens. Bytes per token: normal',len(ATT)*2*H*D*2,{k:c.row for k,c in codecs.items()},'| extra on GPU (MiB)',{k:round(c.extra_bytes/MiB,1) for k,c in codecs.items()},flush=True)
rows,cells=run10(data,earlier,codecs,claim,keep)
same=[r['answer']==earlier[f"{r['id']}|{r['chats_joined']}"] for r in rows if r['condition']=='ours_raw' and f"{r['id']}|{r['chats_joined']}" in earlier]
(root/f'{KIND}-info.json').write_text(json.dumps(dict(model=NAME,revision=REVISION,dtype=str(model.dtype),torch=torch.__version__,transformers=transformers.__version__,weights_mib=round(weights),book_tokens=count,same_as_test9=[sum(same),len(same)],
    bytes_per_token=dict(raw=len(ATT)*2*H*D*2,**{k:c.row for k,c in codecs.items()}),extra_gpu_mib={k:round(c.extra_bytes/MiB,1) for k,c in codecs.items()},bits_per_part={k:c.bits for k,c in codecs.items() if k!='4bit'},directions={k:c.used for k,c in codecs.items() if k!='4bit'})))
print(KIND,'done',flush=True)
