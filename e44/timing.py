def start_measure():
    if device.startswith('cuda'):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()

def finish_measure(start):
    if device.startswith('cuda'):
        torch.cuda.synchronize()
        peak=torch.cuda.max_memory_allocated()/2**20
    else:
        peak=None
    return round(1000*(time.perf_counter()-start),3),peak

def timed_decode(prefix,n,off,q,group):
    start=start_measure()
    trace=generate(prefix,n,off,[q],[group])[0]
    elapsed,peak=finish_measure(start)
    return dict(trace,decode_ms=elapsed,decode_peak_mib=peak,output_tokens=len(trace['tokens']))
