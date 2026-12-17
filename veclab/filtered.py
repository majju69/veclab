import json
import math
import time
import numpy as np
from veclab._hnsw import HNSW
from veclab.config import K,RESULTS,SEED
from veclab.data import subset
from veclab.exact import search
from veclab.metrics import recall


def filtered_truth(base,queries,labels,wants):
    gt=np.empty((len(queries),K),dtype=np.int64)
    for i in range(len(queries)):
        allowed=np.flatnonzero(labels==wants[i])
        ids,_=search(base[allowed],queries[i:i+1],K)
        gt[i]=allowed[ids[0]]
    return gt


def pre_filter(base,queries,labels,wants):
    out=np.empty((len(queries),K),dtype=np.int64)
    for i in range(len(queries)):
        allowed=np.flatnonzero(labels==wants[i])
        d=((base[allowed]-queries[i])**2).sum(1)
        out[i]=allowed[np.argsort(d)[:K]]
    return out


def post_filter(index,queries,labels,wants,s):
    kk=min(index.n,int(math.ceil(2*K/s)))
    ids,_=index.search(queries,kk,kk)
    out=np.full((len(queries),K),-1,dtype=np.int64)
    for i in range(len(queries)):
        j=0
        for x in ids[i]:
            if x>=0 and labels[x]==wants[i]:
                out[i,j]=x
                j+=1
                if j==K:
                    break
    return out,kk


def run_filters(base,queries,index,rng):
    rows=[]
    for s in [0.5,0.1,0.02,0.005]:
        ncat=int(round(1/s))
        labels=rng.integers(0,ncat,len(base)).astype(np.int32)
        wants=rng.integers(0,ncat,len(queries)).astype(np.int32)
        index.set_labels(labels.tolist())
        gt=filtered_truth(base,queries,labels,wants)
        t=time.perf_counter()
        ids=pre_filter(base,queries,labels,wants)
        tpre=time.perf_counter()-t
        t=time.perf_counter()
        pids,kk=post_filter(index,queries,labels,wants,s)
        tpost=time.perf_counter()-t
        index.ndist=0
        t=time.perf_counter()
        gids,_=index.search_label(queries,K,64,wants.tolist())
        tin=time.perf_counter()-t
        nd=index.ndist/len(queries)
        row={"s":s,
             "pre":{"recall":round(recall(ids,gt,K),4),"ms":round(1000*tpre/len(queries),3),
                    "ndist":round(s*len(base),1)},
             "post":{"recall":round(recall(pids,gt,K),4),"ms":round(1000*tpost/len(queries),3),"k_fetched":kk},
             "in_graph":{"recall":round(recall(gids,gt,K),4),"ms":round(1000*tin/len(queries),3),
                         "ndist":round(nd,1)}}
        rows.append(row)
        print(f"selectivity {s}: pre-filter recall {row['pre']['recall']} {row['pre']['ms']} ms ({row['pre']['ndist']:.0f} distances) | post-filter (fetch {kk}) recall {row['post']['recall']} {row['post']['ms']} ms | in-graph recall {row['in_graph']['recall']} {row['in_graph']['ms']} ms ({nd:.0f} distances)",
              flush=True)
    c0=rows[0]["in_graph"]["ndist"]*rows[0]["s"]
    cross=math.sqrt(c0/len(base))
    print(f"model A (cost = c/s, fitted at s=0.5): c = {c0:.0f}; crosses pre-filter (s*n) at s* = sqrt(c/n) = {cross:.4f}")
    for r in rows[1:]:
        print(f"  s={r['s']}: model A predicts {c0/r['s']:.0f} distances, measured {r['in_graph']['ndist']:.0f}")
    ls=[]
    ld=[]
    for r in rows:
        ls.append(math.log(r["s"]))
        ld.append(math.log(r["in_graph"]["ndist"]))
    slope,icpt=np.polyfit(ls,ld,1)
    a=-float(slope)
    c=math.exp(float(icpt))
    cross2=(c/len(base))**(1/(1+a))
    print(f"model B (cost = c*s^-a, fitted on all 4): c = {c:.0f}, a = {a:.2f}; crosses s*n at s* = (c/n)^(1/(1+a)) = {cross2:.4f}")
    return {"rows":rows,"c0":round(c0,1),"crossover_A":round(cross,4),"c":round(c,1),"a":round(a,3),
            "crossover_B":round(cross2,4)}


def run_deletes(base,queries,rng):
    perm=rng.permutation(len(base))
    tomb=HNSW(128,16,200,SEED)
    tomb.add(base)
    hard=HNSW(128,16,200,SEED)
    hard.add(base)
    rows=[]
    for f in [0.1,0.3,0.5]:
        dead=perm[:int(f*len(base))]
        alive=np.sort(perm[int(f*len(base)):])
        gt_local,_=search(base[alive],queries,K)
        gt=alive[gt_local]
        tomb.mark_deleted(dead.tolist())
        hard.remove(dead.tolist())
        fresh=HNSW(128,16,200,SEED)
        fresh.add(base[alive])
        row={"f":f}
        for name,idx in [("tombstone",tomb),("hard_delete",hard),("rebuild",fresh)]:
            idx.ndist=0
            ids,_=idx.search(queries,K,64)
            if name=="rebuild":
                ids=alive[ids]
            row[name]={"recall":round(recall(ids,gt,K),4),"ndist":round(idx.ndist/len(queries),1)}
        rows.append(row)
        print(f"deleted {int(100*f)}%: tombstones recall {row['tombstone']['recall']} ({row['tombstone']['ndist']:.0f} distances) | hard delete, no repair {row['hard_delete']['recall']} ({row['hard_delete']['ndist']:.0f}) | rebuild {row['rebuild']['recall']} ({row['rebuild']['ndist']:.0f})",flush=True)
    return rows


def main():
    base,queries,_=subset("sift",100000)
    queries=queries[:500]
    rng=np.random.default_rng(SEED)
    index=HNSW(128,16,200,SEED)
    index.add(base)
    out={"filters":run_filters(base,queries,index,rng),"deletes":run_deletes(base,queries,rng)}
    (RESULTS/"filtered.json").write_text(json.dumps(out,indent=1))


if __name__=="__main__":
    main()
