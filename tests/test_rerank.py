import numpy as np
from veclab.exact import search
from veclab.rerank import SQ8,certified


def test_certified_is_exact():
    rng=np.random.default_rng(4)
    x=rng.standard_normal((5000,16)).astype(np.float32)
    q=rng.standard_normal((40,16)).astype(np.float32)
    sq=SQ8()
    sq.train(x)
    rec=sq.decode(sq.encode(x))
    err=np.sqrt(((x-rec)**2).sum(1))
    gt,_=search(x,q,10)
    for i in range(len(q)):
        approx=np.sqrt(((rec-q[i])**2).sum(1))
        ids,r,ok=certified(x,approx,err,q[i])
        if ok:
            assert set(ids.tolist())==set(gt[i].tolist())
