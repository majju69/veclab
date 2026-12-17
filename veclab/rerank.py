import json
import numpy as np
from veclab.config import K,RESULTS,SEED
from veclab.data import subset
from veclab.exact import sqdist
from veclab.metrics import recall
from veclab.pq import PQ

RMAX=1000


class SQ8:
    def train(self,x):
        self.lo=x.min(0)
        self.step=(x.max(0)-self.lo)/255
        self.step[self.step==0]=1

    def encode(self,x):
        return np.clip(np.rint((x-self.lo)/self.step),0,255).astype(np.uint8)

    def decode(self,codes):
        return (codes.astype(np.float32)*self.step+self.lo).astype(np.float32)


def certified(base,approx,err,q,k=K):
    order=np.argsort(approx)
    r=k
    while True:
        top=order[:r]
        exact=np.sqrt(((base[top]-q)**2).sum(1))
        best=np.argsort(exact)[:k]
        dk=exact[best[-1]]
        if r>=len(order):
            return top[best],r,True
        rest=order[r:]
        lb=float((approx[rest]-err[rest]).min())
        if lb>=dk:
            return top[best],r,True
        if r>=RMAX:
            return top[best],r,False
        r=min(2*r,RMAX)


def evaluate(name,base,queries,gt,decoded,code_bytes):
    err=np.sqrt(((base-decoded)**2).sum(1))
    approx_all=np.sqrt(sqdist(queries,decoded))
    exact_all=np.sqrt(sqdist(queries,base))
    worst=float((np.abs(approx_all-exact_all)-err[None,:]).max())
    eps=float(err.max())
    srt=np.sort(exact_all,axis=1)
    gap=srt[:,K]-srt[:,K-1]
    gap_ok=float((gap>2*eps).mean())
    fixed={}
    for r in [10,50,100]:
        ids=np.empty((len(queries),K),dtype=np.int64)
        for i in range(len(queries)):
            top=np.argsort(approx_all[i])[:r]
            ex=((base[top]-queries[i])**2).sum(1)
            ids[i]=top[np.argsort(ex)[:K]]
        fixed[str(r)]=round(recall(ids,gt,K),4)
    ids=np.empty((len(queries),K),dtype=np.int64)
    used=[]
    cert=[]
    for i in range(len(queries)):
        ids[i],r,ok=certified(base,approx_all[i],err,queries[i])
        used.append(r)
        cert.append(ok)
    used=np.array(used)
    cert=np.array(cert)
    row={"name":name,"bytes":code_bytes+4,"eps_max":round(eps,1),"eps_median":round(float(np.median(err)),1),
         "bound_violation":round(max(worst,0.0),4),"global_gap_ok":round(gap_ok,4),"fixed_rerank":fixed,
         "certified_share":round(float(cert.mean()),4),"mean_rerank":round(float(used.mean()),1),
         "recall_certified":round(recall(ids[cert],gt[cert],K),4),"recall_all":round(recall(ids,gt,K),4)}
    print(f"{name}: {row['bytes']} bytes/vector; |d^-d| <= e(x) worst slack {row['bound_violation']} (0 = never violated); global eps {eps:.1f}: gap>2eps holds for {100*gap_ok:.1f}% of queries",flush=True)
    print(f"{name}: fixed rerank R=10/50/100 recall {fixed['10']} {fixed['50']} {fixed['100']}; certified for {100*row['certified_share']:.1f}% of queries with mean R {row['mean_rerank']}, recall there {row['recall_certified']}",flush=True)
    return row


def main():
    base,queries,gt=subset("sift",100000)
    queries=queries[:500]
    gt=gt[:500]
    rng=np.random.default_rng(SEED)
    train=base[rng.choice(len(base),20000,replace=False)]
    rows=[]
    sq=SQ8()
    sq.train(train)
    rows.append(evaluate("int8",base,queries,gt,sq.decode(sq.encode(base)),128))
    for m in [32,16]:
        pq=PQ(128,m)
        pq.train(train)
        rows.append(evaluate(f"PQ{m}",base,queries,gt,pq.decode(pq.encode(base)),m))
    (RESULTS/"rerank.json").write_text(json.dumps(rows,indent=1))


if __name__=="__main__":
    main()
