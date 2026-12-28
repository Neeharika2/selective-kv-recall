def save(rows):
    summary=summarize(rows)
    for s in summary:
        g=[r for r in rows if r['split']==s['split'] and r['method']==s['method']]
        old=baseline[s['split']][s['method']]
        s.update(e43_pct=old,delta_pp=round(s['value_pct']-old,2),
            mean_decode_ms=round(mean(r['decode_ms'] for r in g),2),
            mean_tokens=round(mean(r['output_tokens'] for r in g),2),
            max_decode_peak_mib=max((r['decode_peak_mib'] or 0 for r in g)),
            **{k:round(mean(r[k] for r in g),2) for k in ['prefill_ms','selection_ms','full_kv_mib','visible_kv_mib']})
    (root/'rows.json').write_text(json.dumps(rows,allow_nan=False))
    (root/'environment.json').write_text(json.dumps(dict(model='Qwen3-4B',torch=torch.__version__,
        transformers=transformers.__version__,device=device,thinking=False,calibration_count=25,
        complete=len(rows)==700,log_scales=scale.tolist())))
    for name,data in [('answers',rows),('summary',summary)]:
        with (root/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print('Saved',shutil.make_archive(str(root.parent/'e44-results'),'zip',root),flush=True)
    return summary
