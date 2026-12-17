import json
import math
import time
import faiss
import hnswlib
import matplotlib.pyplot as plt
import numpy as np
from veclab._hnsw import HNSW as CHNSW
from veclab.config import K,RESULTS,SEED
from veclab.data import load,subset
from veclab.exact import search
from veclab.hnsw import HNSW as PyHNSW
from veclab.metrics import recall
from veclab.plots import save

EFS=[10,16,32,64,128,256]


def spec_check():
    base,queries,_=subset("sift",100000)
    x=base[:10000]
    q=queries[:300]
    gt,_=search(x,q,K)
    t=time.perf_counter()
    py=PyHNSW(128,16,200)
    py.add(x)
    tpy=time.perf_counter()-t
    t=time.perf_counter()
    c=CHNSW(128,16,200,0)
    c.add(x)
    tc=time.perf_counter()-t
    rows=[]
    for ef in [10,20,40,80]:
        rp=recall(py.search(q,K,ef),gt,K)
        rc=recall(c.search(q,K,ef)[0],gt,K)
        rows.append({"ef":ef,"python":round(rp,4),"cpp":round(rc,4)})
        print(f"10k spec check ef={ef}: python recall {rp:.4f}  C++ recall {rc:.4f}")
    print(f"10k build: python {tpy:.1f} s, C++ {tc:.2f} s ({tpy/tc:.0f}x faster)",flush=True)
    return {"rows":rows,"build_python_s":round(tpy,1),"build_cpp_s":round(tc,2)}


def sweep(name,fn,queries,gt):
    rows=[]
    for ef in EFS:
        t=time.perf_counter()
        ids,ndist=fn(queries,ef)
        sec=time.perf_counter()-t
        row={"ef":ef,"recall":round(recall(ids,gt,K),4),"qps":round(len(queries)/sec,1)}
        if ndist is not None:
            row["ndist"]=round(ndist,1)
        rows.append(row)
        line=f"{name:8s} ef={ef:3d}: recall@10 {row['recall']:.4f}  qps {row['qps']:8.1f}"
        if ndist is not None:
            line+=f"  distances/query {row['ndist']}"
        print(line,flush=True)
    return rows


def million():
    base,queries,gt=load("sift")
    queries=queries[:1000]
    gt=gt[:1000]
    faiss.omp_set_num_threads(1)
    out={}
    t=time.perf_counter()
    c=CHNSW(128,16,200,0)
    c.add(base)
    out["build_s"]={"ours":round(time.perf_counter()-t,1)}
    print(f"ours: built 1M in {out['build_s']['ours']} s",flush=True)

    def ours(q,ef):
        c.ndist=0
        ids,_=c.search(q,K,ef)
        return ids,c.ndist/len(q)
    out["ours"]=sweep("ours",ours,queries,gt)
    del c
    t=time.perf_counter()
    h=hnswlib.Index("l2",128)
    h.init_index(len(base),16,200,SEED)
    h.set_num_threads(1)
    h.add_items(base)
    out["build_s"]["hnswlib"]=round(time.perf_counter()-t,1)
    print(f"hnswlib: built 1M in {out['build_s']['hnswlib']} s",flush=True)

    def hl(q,ef):
        h.set_ef(max(ef,K))
        ids,_=h.knn_query(q,K)
        return ids,None
    out["hnswlib"]=sweep("hnswlib",hl,queries,gt)
    del h
    t=time.perf_counter()
    f=faiss.IndexHNSWFlat(128,16)
    f.hnsw.efConstruction=200
    f.add(base)
    out["build_s"]["faiss"]=round(time.perf_counter()-t,1)
    print(f"faiss: built 1M in {out['build_s']['faiss']} s",flush=True)

    def fs(q,ef):
        f.hnsw.efSearch=max(ef,K)
        _,ids=f.search(q,K)
        return ids,None
    out["faiss"]=sweep("faiss",fs,queries,gt)
    fig,ax=plt.subplots(figsize=(6,4))
    for name in ["ours","hnswlib","faiss"]:
        r=[]
        s=[]
        for row in out[name]:
            r.append(row["recall"])
            s.append(row["qps"])
        ax.plot(r,s,marker="o",label=name)
    ax.set_yscale("log")
    ax.set_xlabel("recall@10")
    ax.set_ylabel("queries per second (1 thread)")
    ax.set_title("HNSW on SIFT-1M, M=16, efConstruction=200")
    ax.legend()
    save(fig,"hnsw_pareto.png")
    return out


def scaling():
    base,_,_=load("sift")
    _,queries,_=subset("sift",100000)
    q=queries[:500]
    rng=np.random.default_rng(SEED)
    perm=rng.permutation(len(base))
    rows=[]
    for n in [10000,30000,100000,300000]:
        x=base[perm[:n]]
        gt,_=search(x,q,K)
        c=CHNSW(128,16,200,0)
        c.add(x)
        c.ndist=0
        ids,_=c.search(q,K,64)
        nd=c.ndist/len(q)
        rows.append({"n":n,"ndist":round(nd,1),"recall":round(recall(ids,gt,K),4)})
        print(f"n={n:7d}: distances/query {nd:7.1f} (brute force {n})  recall@10 {rows[-1]['recall']:.4f}",
              flush=True)
    ns=[]
    ys=[]
    for r in rows:
        ns.append(r["n"])
        ys.append(r["ndist"])
    ln=np.log(np.array(ns,dtype=float))
    y=np.array(ys)
    a=np.vstack([np.ones_like(ln),ln]).T
    coef,*_=np.linalg.lstsq(a,y,rcond=None)
    pred=a@coef
    r2=1-((y-pred)**2).sum()/((y-y.mean())**2).sum()
    print(f"fit: distances/query = {coef[0]:.0f} + {coef[1]:.0f} ln n   (R^2 {r2:.3f})")
    return {"rows":rows,"a":round(float(coef[0]),1),"b":round(float(coef[1]),1),"r2":round(float(r2),4)}


def main():
    out={"spec":spec_check(),"scaling":scaling(),"million":million()}
    (RESULTS/"hnsw.json").write_text(json.dumps(out,indent=1))


if __name__=="__main__":
    main()
