import numpy as np

def sqdist(queries,base):
    qq=(queries*queries).sum(1)[:,None]
    bb=(base*base).sum(1)[None,:]
    return np.maximum(qq-2*queries@base.T+bb,0)

def search(base,queries,k,chunk=64):
    bb=(base*base).sum(1)
    ids=np.empty((len(queries),k),dtype=np.int64)
    dist=np.empty((len(queries),k),dtype=np.float32)
    for s in range(0,len(queries),chunk):
        q=queries[s:s+chunk]
        d=q@base.T
        d*=-2
        d+=bb
        part=np.argpartition(d,k,axis=1)[:,:k]
        pd=np.take_along_axis(d,part,1)
        order=np.argsort(pd,axis=1)
        ids[s:s+chunk]=np.take_along_axis(part,order,1)
        qq=(q*q).sum(1)[:,None]
        dist[s:s+chunk]=np.maximum(np.take_along_axis(pd,order,1)+qq,0)
    return ids,dist