import json
import math
import numpy as np
from veclab.config import K,RESULTS,SEED
from veclab.data import subset
from veclab.exact import search
from veclab.metrics import recall


def project(x,k,seed=SEED):
    rng=np.random.default_rng(seed)
    g=rng.standard_normal((x.shape[1],k)).astype(np.float32)/math.sqrt(k)
    return x@g,g


def pair_ratios(x,y):
    i,j=np.triu_indices(len(x),1)
    d=((x[i]-x[j])**2).sum(1)
    e=((y[i]-y[j])**2).sum(1)
    return e/d


def tail_bound(k,eps):
    return min(1.0,2*math.exp(-k*(eps*eps/2-eps**3/3)/2))


def k_needed(n,eps):
    return math.ceil(4*math.log(n)/(eps*eps/2-eps**3/3))


def main():
    base,queries,gt=subset("sift",100000)
    pts=base[:1000]
    out={"pairs":[],"recall":[],"k_needed":{}}
    for eps in [0.1,0.2,0.3,0.5]:
        out["k_needed"][str(eps)]=k_needed(len(pts),eps)
        print(f"JL bound for n=1000, eps={eps}: k >= {out['k_needed'][str(eps)]} (d is only 128)")
    for k in [8,16,32,64,128]:
        y,_=project(pts,k)
        r=pair_ratios(pts,y)
        for eps in [0.1,0.3,0.5]:
            bad=float(np.mean(np.abs(r-1)>eps))
            row={"k":k,"eps":eps,"bad":round(bad,4),"bound":round(tail_bound(k,eps),4)}
            out["pairs"].append(row)
            print(f"k={k:3d} eps={eps}: pairs outside 1±eps {bad:.4f}  bound {row['bound']:.4f}")
    for k in [8,16,32,64]:
        yb,g=project(base,k)
        yq=queries@g
        ids,_=search(yb,yq,K)
        rec=recall(ids,gt,K)
        ids100,_=search(yb,yq,100)
        rer=rerank(base,queries,ids100)
        rec2=recall(rer,gt,K)
        out["recall"].append({"k":k,"recall":round(rec,4),"rerank100":round(rec2,4)})
        print(f"search in {k} dims: recall@10 {rec:.4f}, rerank top-100 exactly: {rec2:.4f}")
    (RESULTS/"jl.json").write_text(json.dumps(out,indent=1))


def rerank(base,queries,cand,k=K):
    out=np.empty((len(queries),k),dtype=np.int64)
    for i in range(len(queries)):
        c=cand[i]
        d=((base[c]-queries[i])**2).sum(1)
        out[i]=c[np.argsort(d)[:k]]
    return out


if __name__=="__main__":
    main()
