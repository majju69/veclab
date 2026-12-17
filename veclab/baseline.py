import json
import faiss
import numpy as np
from veclab.config import K,RESULTS
from veclab.data import load
from veclab.exact import search
from veclab.metrics import qps,recall,timed

def main():
    base,queries,gt=load("sift")
    out={}
    found,sec=timed(search,base,queries[:1000],K)
    ids=found[0]
    out["numpy"]={"recall":recall(ids,gt[:1000],K),"qps":round(qps(sec,1000),1)}
    print(f"numpy brute force (1,000 queries): recall@10 {out['numpy']['recall']:.4f} qps {out['numpy']['qps']}",flush=True)
    index=faiss.IndexFlatL2(base.shape[1])
    index.add(base)
    (dist,ids),sec=timed(index.search,queries,K)
    out["faiss_flat"]={"recall":recall(ids,gt,K),"qps":round(qps(sec,len(queries)),1)}
    print(f"faiss IndexFlatL2 (10,000 queries): recall@10 {out['faiss_flat']['recall']:.4f} qps {out['faiss_flat']['qps']}")
    out["bytes_per_vector"]=base.shape[1]*4
    out["index_mb"]=round(base.nbytes/1e6,1)
    print(f"memory: {out['bytes_per_vector']} bytes per vector, {out['index_mb']} MB for {len(base)} vectors")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/"baseline.json").write_text(json.dumps(out,indent=1))

if __name__=="__main__":
    main()