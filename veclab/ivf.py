import json
import time
import faiss
import numpy as np
from veclab.config import K,RESULTS,SEED
from veclab.data import subset
from veclab.exact import sqdist
from veclab.jl import rerank
from veclab.kmeans import assign,kmeans
from veclab.metrics import recall
from veclab.pq import PQ,topk


class IVF:
    def __init__(self,nlist):
        self.nlist=nlist

    def build(self,base,train,pq_m=0):
        self.centroids,_,_=kmeans(train,self.nlist,20)
        labels,_=assign(base,self.centroids)
        self.lists=[]
        for c in range(self.nlist):
            self.lists.append(np.flatnonzero(labels==c))
        self.base=base
        self.pq=None
        if pq_m:
            tl,_=assign(train,self.centroids)
            self.pq=PQ(base.shape[1],pq_m)
            self.pq.train(train-self.centroids[tl])
            self.codes=self.pq.encode(base-self.centroids[labels])

    def sizes(self):
        out=np.empty(self.nlist,dtype=np.int64)
        for c in range(self.nlist):
            out[c]=len(self.lists[c])
        return out

    def search(self,queries,k,nprobe):
        ids=np.full((len(queries),k),-1,dtype=np.int64)
        scanned=0
        cd=sqdist(queries,self.centroids)
        for i in range(len(queries)):
            probe=np.argsort(cd[i])[:nprobe]
            parts=[]
            dists=[]
            for c in probe:
                lst=self.lists[c]
                if len(lst)==0:
                    continue
                parts.append(lst)
                if self.pq is None:
                    dists.append(((self.base[lst]-queries[i])**2).sum(1))
                else:
                    dists.append(self.pq.adc(queries[i]-self.centroids[c],self.codes[lst]))
            cand=np.concatenate(parts)
            d=np.concatenate(dists)
            scanned+=len(cand)
            kk=min(k,len(cand))
            if kk<len(cand):
                ids[i,:kk]=cand[topk(d,kk)]
            else:
                ids[i,:kk]=cand[np.argsort(d)]
        return ids,scanned/len(queries)


def cell_ranks(ivf,base,queries,gt):
    labels,_=assign(base,ivf.centroids)
    cd=sqdist(queries,ivf.centroids)
    ranks=np.empty((len(queries),K),dtype=np.int64)
    for i in range(len(queries)):
        order=np.argsort(cd[i])
        pos=np.empty(ivf.nlist,dtype=np.int64)
        pos[order]=np.arange(ivf.nlist)
        ranks[i]=pos[labels[gt[i,:K]]]
    return ranks


def main():
    base,queries,gt=subset("sift",100000)
    _,cq,cgt=subset("sift",100000,"calib")
    rng=np.random.default_rng(SEED)
    train=base[rng.choice(len(base),20000,replace=False)]
    nlist=256
    ivf=IVF(nlist)
    ivf.build(base,train,pq_m=16)
    sizes=ivf.sizes()
    imbalance=float(nlist*((sizes/len(base))**2).sum())
    print(f"nlist {nlist}: list sizes min {sizes.min()} median {int(np.median(sizes))} max {sizes.max()}; imbalance factor {imbalance:.3f}")
    ranks=cell_ranks(ivf,base,cq,cgt)
    fi=faiss.IndexIVFFlat(faiss.IndexFlatL2(base.shape[1]),base.shape[1],nlist)
    fi.train(train)
    fi.add(base)
    out={"nlist":nlist,"imbalance":round(imbalance,3),"rows":[]}
    for nprobe in [1,2,4,8,16,32,64]:
        pred=float((ranks<nprobe).mean())
        flat_ivf=ivf.pq
        ivf.pq=None
        t=time.perf_counter()
        ids,scanned=ivf.search(queries,K,nprobe)
        sec=time.perf_counter()-t
        ivf.pq=flat_ivf
        rec=recall(ids,gt,K)
        pids,_=ivf.search(queries,100,nprobe)
        recpq=recall(pids,gt,K)
        recrr=recall(rerank(base,queries,pids),gt,K)
        fi.nprobe=nprobe
        _,fids=fi.search(queries,K)
        uniform=nprobe*len(base)/nlist
        row={"nprobe":nprobe,"predicted":round(pred,4),"ivf_flat":round(rec,4),
             "faiss_ivf_flat":round(recall(fids,gt,K),4),
             "ivf_pq":round(recpq,4),"ivf_pq_rerank100":round(recrr,4),"scanned":round(scanned,1),
             "scanned_uniform":round(uniform,1),"scanned_imbalance":round(uniform*imbalance,1),
             "ms_per_query":round(1000*sec/len(queries),3)}
        out["rows"].append(row)
        print(f"nprobe {nprobe:2d}: recall predicted {row['predicted']} measured {row['ivf_flat']} faiss {row['faiss_ivf_flat']} | IVF-PQ {row['ivf_pq']} +rerank {row['ivf_pq_rerank100']} | scanned {row['scanned']} (uniform {row['scanned_uniform']}, x imbalance {row['scanned_imbalance']})",flush=True)
    (RESULTS/"ivf.json").write_text(json.dumps(out,indent=1))


if __name__=="__main__":
    main()
