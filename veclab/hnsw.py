import heapq
import math
import random
import numpy as np


class HNSW:

    def __init__(self,dim,M=16,ef_construction=200,seed=0):
        self.dim=dim
        self.M=M
        self.M0=2*M
        self.efc=ef_construction
        self.ml=1/math.log(M)
        self.rng=random.Random(seed)
        self.data=np.empty((0,dim),dtype=np.float32)
        self.links=[]
        self.entry=-1
        self.top=-1
        self.ndist=0

    def dist(self,q,i):
        self.ndist+=1
        d=self.data[i]-q
        return float(d@d)

    def greedy(self,q,ep,layer):
        best=self.dist(q,ep)
        moved=True
        while moved:
            moved=False
            for nb in self.links[ep][layer]:
                d=self.dist(q,nb)
                if d<best:
                    best=d
                    ep=nb
                    moved=True
        return ep

    def layer_search(self,q,ep,ef,layer):
        d0=self.dist(q,ep)
        seen={ep}
        cand=[(d0,ep)]
        res=[(-d0,ep)]
        while cand:
            d,c=heapq.heappop(cand)
            if d>-res[0][0] and len(res)>=ef:
                break
            for nb in self.links[c][layer]:
                if nb in seen:
                    continue
                seen.add(nb)
                dn=self.dist(q,nb)
                if len(res)<ef or dn<-res[0][0]:
                    heapq.heappush(cand,(dn,nb))
                    heapq.heappush(res,(-dn,nb))
                    if len(res)>ef:
                        heapq.heappop(res)
        out=[]
        for d,i in res:
            out.append((-d,i))
        out.sort()
        return out

    def select(self,cands,m):
        out=[]
        for d,c in sorted(cands):
            if len(out)>=m:
                break
            keep=True
            for r in out:
                if self.dist(self.data[c],r)<d:
                    keep=False
                    break
            if keep:
                out.append(c)
        return out

    def shrink(self,node,layer):
        cap=self.M
        if layer==0:
            cap=self.M0
        lst=self.links[node][layer]
        if len(lst)<=cap:
            return
        cands=[]
        for nb in lst:
            cands.append((self.dist(self.data[node],nb),nb))
        self.links[node][layer]=self.select(cands,cap)

    def insert(self,x):
        idx=len(self.links)
        self.data=np.vstack([self.data,x[None,:]])
        level=int(-math.log(1-self.rng.random())*self.ml)
        lists=[]
        for layer in range(level+1):
            lists.append([])
        self.links.append(lists)
        if self.entry<0:
            self.entry=idx
            self.top=level
            return
        ep=self.entry
        for layer in range(self.top,level,-1):
            ep=self.greedy(x,ep,layer)
        for layer in range(min(level,self.top),-1,-1):
            cands=self.layer_search(x,ep,self.efc,layer)
            nbs=self.select(cands,self.M)
            self.links[idx][layer]=nbs
            for nb in nbs:
                self.links[nb][layer].append(idx)
                self.shrink(nb,layer)
            ep=cands[0][1]
        if level>self.top:
            self.top=level
            self.entry=idx

    def add(self,xs):
        for x in xs:
            self.insert(x)

    def search(self,queries,k,ef):
        ids=np.full((len(queries),k),-1,dtype=np.int64)
        for i in range(len(queries)):
            q=queries[i]
            ep=self.entry
            for layer in range(self.top,0,-1):
                ep=self.greedy(q,ep,layer)
            res=self.layer_search(q,ep,max(ef,k),0)
            for j in range(min(k,len(res))):
                ids[i,j]=res[j][1]
        return ids
