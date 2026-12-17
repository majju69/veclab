import json
import faiss
import numpy as np
from veclab.config import K,RESULTS,SEED
from veclab.data import subset
from veclab.exact import sqdist
from veclab.jl import rerank
from veclab.kmeans import assign,kmeans
from veclab.metrics import recall


class PQ:

    def __init__(self,d,m,nbits=8):
        self.d=d
        self.m=m
        self.ks=1<<nbits
        self.ds=d//m
        self.codebooks=None

    def train(self,x,iters=20):
        books=[]
        for j in range(self.m):
            sub=np.ascontiguousarray(x[:,j*self.ds:(j+1)*self.ds])
            c,_,_=kmeans(sub,self.ks,iters,SEED+j)
            books.append(c)
        self.codebooks=np.stack(books)

    def encode(self,x):
        codes=np.empty((len(x),self.m),dtype=np.uint8)
        for j in range(self.m):
            sub=np.ascontiguousarray(x[:,j*self.ds:(j+1)*self.ds])
            labels,_=assign(sub,self.codebooks[j])
            codes[:,j]=labels
        return codes

    def decode(self,codes):
        out=np.empty((len(codes),self.d),dtype=np.float32)
        for j in range(self.m):
            out[:,j*self.ds:(j+1)*self.ds]=self.codebooks[j][codes[:,j]]
        return out

    def tables(self,q):
        t=np.empty((self.m,self.ks),dtype=np.float32)
        for j in range(self.m):
            t[j]=sqdist(q[None,j*self.ds:(j+1)*self.ds],self.codebooks[j])[0]
        return t

    def adc(self,q,codes):
        t=self.tables(q)
        return t[np.arange(self.m),codes].sum(1)

    def sdc(self,q,codes):
        qc=self.encode(q[None,:])[0]
        total=np.zeros(len(codes),dtype=np.float32)
        for j in range(self.m):
            c=self.codebooks[j]
            t=sqdist(c[qc[j]][None,:],c)[0]
            total+=t[codes[:,j]]
        return total


def topk(d,k):
    part=np.argpartition(d,k)[:k]
    return part[np.argsort(d[part])]


def search(pq,codes,queries,k,mode="adc"):
    ids=np.empty((len(queries),k),dtype=np.int64)
    for i in range(len(queries)):
        if mode=="adc":
            d=pq.adc(queries[i],codes)
        else:
            d=pq.sdc(queries[i],codes)
        ids[i]=topk(d,k)
    return ids


def main():
    base,queries,gt=subset("sift",100000)
    rng=np.random.default_rng(SEED)
    train=base[rng.choice(len(base),20000,replace=False)]
    out=[]
    for m in [4,8,16,32]:
        pq=PQ(base.shape[1],m)
        pq.train(train)
        codes=pq.encode(base)
        rec=pq.decode(codes)
        err=((base-rec)**2).sum(1)
        parts=0.0
        for j in range(m):
            s=slice(j*pq.ds,(j+1)*pq.ds)
            parts+=float(((base[:,s]-rec[:,s])**2).sum(1).mean())
        adc=search(pq,codes,queries,100)
        sdc=search(pq,codes,queries,K,"sdc")
        fp=faiss.IndexPQ(base.shape[1],m,8)
        fp.train(train)
        fp.add(base)
        _,fids=fp.search(queries,K)
        row={"m":m,"bytes":m,"mse":round(float(err.mean()),1),"sum_of_parts":round(parts,1),
             "adc":round(recall(adc,gt,K),4),"sdc":round(recall(sdc,gt,K),4),
             "adc_rerank100":round(recall(rerank(base,queries,adc),gt,K),4),"faiss_pq":round(recall(fids,gt,K),4)}
        out.append(row)
        print(f"M={m:2d} ({m} bytes, {512//m}x smaller): MSE {row['mse']} = sum over subspaces {row['sum_of_parts']}; recall@10 ADC {row['adc']} SDC {row['sdc']} ADC+rerank100 {row['adc_rerank100']} faiss {row['faiss_pq']}",flush=True)
    (RESULTS/"pq.json").write_text(json.dumps(out,indent=1))


if __name__=="__main__":
    main()
