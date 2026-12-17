import json
import math
import numpy as np
from veclab.config import K,RESULTS,SEED
from veclab.data import subset
from veclab.metrics import recall


def hashes(x,planes):
    bits=(x@planes>0).astype(np.uint64)
    w=(np.uint64(1)<<np.arange(planes.shape[1],dtype=np.uint64))
    return (bits*w).sum(1)


def collision_check(base,queries,gt,rng,nbits=256,npairs=20000):
    planes=rng.standard_normal((base.shape[1],nbits)).astype(np.float32)
    i=rng.integers(0,len(base),npairs)
    j=rng.integers(0,len(base),npairs)
    a=np.concatenate([base[i],np.repeat(queries,100,axis=0)])
    b=np.concatenate([base[j],base[gt[:,:100].reshape(-1)]])
    cos=np.clip((a*b).sum(1),-1,1)
    theta=np.arccos(cos)
    same=((a@planes>0)==(b@planes>0)).mean(1)
    rows=[]
    edges=np.linspace(0,math.pi,9)
    for a,b in zip(edges[:-1],edges[1:]):
        m=(theta>=a)&(theta<b)
        if m.sum()<50:
            continue
        mid=float(theta[m].mean())
        rows.append({"theta":round(mid,3),"measured":round(float(same[m].mean()),4),
                     "theory":round(1-mid/math.pi,4),"pairs":int(m.sum())})
    return rows


def lsh_search(base,queries,b,L,rng):
    tables=[]
    planes=[]
    for t in range(L):
        p=rng.standard_normal((base.shape[1],b)).astype(np.float32)
        h=hashes(base,p)
        d={}
        for idx in range(len(h)):
            d.setdefault(int(h[idx]),[]).append(idx)
        tables.append(d)
        planes.append(p)
    cands=[]
    for q in range(len(queries)):
        s=set()
        for t in range(L):
            hq=int(hashes(queries[q:q+1],planes[t])[0])
            s.update(tables[t].get(hq,[]))
        cands.append(np.array(sorted(s),dtype=np.int64))
    return cands


def predicted_recall(base,queries,gt,b,L):
    total=0.0
    for q in range(len(queries)):
        cos=np.clip(base[gt[q,:K]]@queries[q],-1,1)
        p=1-np.arccos(cos)/math.pi
        total+=float((1-(1-p**b)**L).mean())
    return total/len(queries)


def main():
    base,queries,gt=subset("glove",100000)
    rng=np.random.default_rng(SEED)
    out={"collision":collision_check(base,queries,gt,rng),"tables":[]}
    for r in out["collision"]:
        print(f"theta {r['theta']:.3f}: bits equal {r['measured']:.4f}  theory 1-theta/pi {r['theory']:.4f}")
    for b,L in [(4,8),(6,16),(8,32),(8,64),(10,64)]:
        cands=lsh_search(base,queries,b,L,rng)
        found=np.full((len(queries),K),-1,dtype=np.int64)
        for q in range(len(queries)):
            c=cands[q]
            if len(c)==0:
                continue
            d=((base[c]-queries[q])**2).sum(1)
            top=c[np.argsort(d)[:K]]
            found[q,:len(top)]=top
        rec=recall(found,gt,K)
        total=0
        for c in cands:
            total+=len(c)
        frac=total/len(cands)/len(base)
        pred=predicted_recall(base,queries,gt,b,L)
        out["tables"].append({"b":b,"L":L,"recall":round(rec,4),"predicted":round(pred,4),"scanned":round(frac,4)})
        print(f"b={b:2d} L={L:2d}: recall@10 {rec:.4f}  predicted {pred:.4f}  scanned {100*frac:.2f}% of the base")
    (RESULTS/"lsh.json").write_text(json.dumps(out,indent=1))


if __name__=="__main__":
    main()
