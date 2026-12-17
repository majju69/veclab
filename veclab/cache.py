import json
import math
from collections import OrderedDict
import matplotlib.pyplot as plt
import numpy as np
from veclab.config import RESULTS,SEED
from veclab.plots import save
from veclab.qqp import load

DELTA=0.05


def split(comp,pairs,rng):
    ncomp=int(comp.max())+1
    side=rng.integers(0,2,ncomp)
    keep=side[comp[pairs[:,0]]]==side[comp[pairs[:,1]]]
    p=pairs[keep]
    s=side[comp[p[:,0]]]
    return p[s==0],p[s==1],side


def pair_sims(emb,p):
    return (emb[p[:,0]]*emb[p[:,1]]).sum(1)


def learn_then_test(sims,dup,alpha,delta=DELTA):
    order=np.argsort(-sims)
    s=sims[order]
    wrong=1-dup[order]
    chosen=None
    grid=np.arange(0.99,0.5,-0.005)
    for tau in grid:
        n=int((s>=tau).sum())
        if n==0:
            continue
        fdr=float(wrong[:n].mean())
        ucb=fdr+math.sqrt(math.log(1/delta)/(2*n))
        if ucb>alpha:
            break
        chosen=float(tau)
    return chosen


def thresholds(emb,cal,test):
    rows=[]
    sc=pair_sims(emb,cal)
    st=pair_sims(emb,test)
    for alpha in [0.2,0.1,0.05]:
        tau=learn_then_test(sc,cal[:,2],alpha)
        if tau is None:
            rows.append({"alpha":alpha,"tau":None})
            print(f"target false-hit rate {alpha}: no threshold certified")
            continue
        hit=st>=tau
        fdr=float((1-test[hit,2]).mean())
        rec=float(hit[test[:,2]==1].mean())
        rows.append({"alpha":alpha,"tau":round(tau,3),"test_false_hit":round(fdr,4),"test_dup_recall":round(rec,4),
                     "test_hits":int(hit.sum())})
        print(f"target false-hit rate {alpha} (95% conf.): tau {tau:.3f} -> test false-hit rate {fdr:.4f}, duplicates caught {rec:.4f}")
    return rows


def zipf(n,s,rng):
    w=1/np.arange(1,n+1)**s
    p=w/w.sum()
    return p[rng.permutation(n)]


def che_time(p,c):
    if c>=len(p):
        return math.inf
    lo=0.0
    hi=1.0
    while (1-np.exp(-p*hi)).sum()<c:
        hi*=2
    for it in range(100):
        mid=(lo+hi)/2
        if (1-np.exp(-p*mid)).sum()<c:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def match_prob(emb,members,tau):
    h=np.ones(len(members))
    for i in range(len(members)):
        m=members[i]
        if len(m)>1:
            e=emb[m]
            h[i]=float(((e@e.T)>=tau).mean())
    return h


def predict(p,h,c):
    t=che_time(p,c)
    if math.isinf(t):
        return float((p*h).sum())
    return float((p*h*(1-np.exp(-p*t))).sum())


class LRU:
    def __init__(self,cap,dim):
        self.cap=cap
        self.vecs=np.zeros((cap,dim),dtype=np.float32)
        self.intent=np.full(cap,-1,dtype=np.int64)
        self.owner=np.full(cap,-1,dtype=np.int64)
        self.order=OrderedDict()
        self.free=list(range(cap-1,-1,-1))

    def lookup(self,v):
        if not self.order:
            return -1,-1.0
        sims=self.vecs@v
        sims[self.intent<0]=-2
        j=int(sims.argmax())
        return j,float(sims[j])

    def touch(self,j):
        self.order.move_to_end(j)

    def insert(self,v,intent,owner):
        if self.free:
            j=self.free.pop()
        else:
            j,_=self.order.popitem(last=False)
        self.vecs[j]=v
        self.intent[j]=intent
        self.owner[j]=owner
        self.order[j]=True


def simulate(emb,members,p,caches,tau,steps,rng,tenants=None):
    hits=0
    wrong=0
    cross=0
    counted=0
    if tenants is None:
        owners=np.zeros(steps,dtype=np.int64)
        draws=[rng.choice(len(p),steps,p=p)]
    else:
        owners=rng.integers(0,len(tenants),steps)
        draws=[]
        for pt in tenants:
            draws.append(rng.choice(len(pt),steps,p=pt))
    picks=rng.random(steps)
    for t in range(steps):
        owner=int(owners[t])
        i=int(draws[owner][t])
        m=members[i]
        v=emb[m[int(picks[t]*len(m))]]
        cache=caches[0]
        if len(caches)>1:
            cache=caches[owner]
        j,s=cache.lookup(v)
        warm=t>=steps//2
        if j>=0 and s>=tau:
            cache.touch(j)
            if warm:
                hits+=1
                if cache.intent[j]!=i:
                    wrong+=1
                if cache.owner[j]!=owner:
                    cross+=1
        else:
            cache.insert(v,i,owner)
        if warm:
            counted+=1
    return {"hit":round(hits/counted,4),"false_hit":round(wrong/max(hits,1),4),
            "cross_tenant":round(cross/max(hits,1),4)}


def groups(comp,side,which,rng,n):
    ids=np.flatnonzero(side[comp]==which)
    by={}
    for q in ids:
        by.setdefault(int(comp[q]),[]).append(int(q))
    keys=sorted(by)
    pick=rng.choice(len(keys),min(n,len(keys)),replace=False)
    members=[]
    for k in pick:
        members.append(np.array(by[keys[k]]))
    return members


def main():
    emb,comp,pairs,_=load()
    rng=np.random.default_rng(SEED)
    cal,test,side=split(comp,pairs,rng)
    print(f"calibration pairs {len(cal)}, test pairs {len(test)} (split by intent, so no question is in both)")
    out={"thresholds":thresholds(emb,cal,test)}
    tau=out["thresholds"][1]["tau"]
    members=groups(comp,side,1,rng,20000)
    multi=0
    for m in members:
        if len(m)>1:
            multi+=1
    print(f"stream intents: {len(members)} ({multi} with 2+ paraphrases); tau {tau}")
    h=match_prob(emb,members,tau)
    steps=40000
    out["model"]=[]
    for s in [0.8,1.0,1.2]:
        p=zipf(len(members),s,rng)
        for c in [500,2000,8000]:
            pred=predict(p,h,c)
            sim=simulate(emb,members,p,[LRU(c,emb.shape[1])],tau,steps,rng)
            row={"s":s,"capacity":c,"predicted":round(pred,4),**sim}
            out["model"].append(row)
            print(f"zipf s={s} capacity {c:5d}: hit rate predicted {pred:.4f} simulated {sim['hit']:.4f}  false hits {sim['false_hit']:.4f}",flush=True)
    para=[]
    for m in members:
        if len(m)>1:
            para.append(m)
    p=zipf(len(para),1.0,rng)
    out["sweep"]=[]
    print(f"threshold sweep on the {len(para)} intents with 2+ paraphrases, capacity 1000; assumed costs: embed + search 20 ms, LLM call 1500 ms and $0.002")
    for t in [0.75,0.8,0.85,0.9,0.95]:
        sim=simulate(emb,para,p,[LRU(1000,emb.shape[1])],t,steps,rng)
        miss=1-sim["hit"]
        latency=20+miss*1500
        cost=1000*miss*0.002
        row={"tau":t,**sim,"ms":round(latency,1),"usd_per_1k":round(cost,3)}
        out["sweep"].append(row)
        print(f"tau {t}: hit {sim['hit']:.4f} false hits {sim['false_hit']:.4f} -> mean latency {latency:.0f} ms, ${cost:.3f} per 1k requests",flush=True)
    nt=4
    tenants=[]
    for k in range(nt):
        tenants.append(zipf(len(members),1.0,rng))
    shared=simulate(emb,members,None,[LRU(2000,emb.shape[1])],tau,steps,rng,tenants)
    parts=[]
    for k in range(nt):
        parts.append(LRU(2000//nt,emb.shape[1]))
    split_res=simulate(emb,members,None,parts,tau,steps,rng,tenants)
    out["tenants"]={"shared":shared,"partitioned":split_res}
    print(f"4 tenants, 2000 entries: shared hit {shared['hit']:.4f} (served from another tenant {shared['cross_tenant']:.4f}) | partitioned hit {split_res['hit']:.4f} (cross-tenant {split_res['cross_tenant']:.4f})")
    fig,ax=plt.subplots(figsize=(5,4))
    xs=[]
    ys=[]
    for row in out["model"]:
        xs.append(row["predicted"])
        ys.append(row["hit"])
    ax.scatter(xs,ys)
    ax.plot([0,1],[0,1],color="grey",linewidth=1)
    ax.set_xlabel("predicted hit rate (Che approximation)")
    ax.set_ylabel("simulated hit rate (LRU)")
    ax.set_title("Semantic cache on QQP intents")
    save(fig,"cache_model.png")
    (RESULTS/"cache.json").write_text(json.dumps(out,indent=1))


if __name__=="__main__":
    main()
