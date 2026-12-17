import numpy as np
from veclab._hnsw import HNSW
from veclab.exact import search
from veclab.metrics import recall


def build(n=3000,d=16):
    rng=np.random.default_rng(3)
    x=rng.standard_normal((n,d)).astype(np.float32)
    q=rng.standard_normal((100,d)).astype(np.float32)
    index=HNSW(d,8,100,0)
    index.add(x)
    return x,q,index


def test_recall():
    x,q,index=build()
    gt,_=search(x,q,10)
    ids,_=index.search(q,10,100)
    assert recall(ids,gt,10)>=0.95


def test_degree_caps():
    x,q,index=build()
    for i in range(index.n):
        assert len(index.neighbors(i,0))<=16


def test_labels_and_tombstones():
    x,q,index=build()
    labels=np.arange(index.n)%5
    index.set_labels(labels.tolist())
    ids,_=index.search_label(q,10,64,[2]*len(q))
    assert (labels[ids]==2).all()
    dead=list(range(0,index.n,3))
    index.mark_deleted(dead)
    ids,_=index.search(q,10,64)
    assert not np.isin(ids,dead).any()


def test_remove_drops_edges():
    x,q,index=build()
    dead=list(range(0,index.n,4))
    index.remove(dead)
    gone=set(dead)
    for i in range(index.n):
        for nb in index.neighbors(i,0):
            assert nb not in gone
