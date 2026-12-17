import time
import numpy as np

def recall(found,gt,k=10):
    hits=0
    for i in range(len(found)):
        hits+=len(set(found[i][:k].tolist())&set(gt[i][:k].tolist()))
    return hits/(len(found)*k)

def timed(fn,*args):
    start=time.perf_counter()
    out=fn(*args)
    return out,time.perf_counter()-start

def qps(seconds,nq):
    return nq/seconds