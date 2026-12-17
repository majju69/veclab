import numpy as np
from veclab.config import SEED
from veclab.exact import sqdist


def assign(x,centroids,chunk=8192):
    labels=np.empty(len(x),dtype=np.int64)
    dist=np.empty(len(x),dtype=np.float32)
    for s in range(0,len(x),chunk):
        d=sqdist(x[s:s+chunk],centroids)
        labels[s:s+chunk]=d.argmin(1)
        dist[s:s+chunk]=d.min(1)
    return labels,dist


def kmeans(x,k,iters=20,seed=SEED):
    rng=np.random.default_rng(seed)
    centroids=x[rng.choice(len(x),k,replace=False)].copy()
    for it in range(iters):
        labels,dist=assign(x,centroids)
        sums=np.zeros_like(centroids)
        np.add.at(sums,labels,x)
        counts=np.bincount(labels,minlength=k)
        for c in range(k):
            if counts[c]>0:
                centroids[c]=sums[c]/counts[c]
            else:
                centroids[c]=x[rng.integers(len(x))]
    labels,dist=assign(x,centroids)
    return centroids,labels,float(dist.mean())