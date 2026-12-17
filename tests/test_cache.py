import numpy as np
from veclab.cache import LRU,che_time,learn_then_test


def test_che_time_fills_capacity():
    p=1/np.arange(1,1001)
    p=p/p.sum()
    t=che_time(p,100)
    assert abs((1-np.exp(-p*t)).sum()-100)<1e-6


def test_lru_evicts_oldest():
    c=LRU(2,2)
    c.insert(np.array([1,0],dtype=np.float32),0,0)
    c.insert(np.array([0,1],dtype=np.float32),1,0)
    j,s=c.lookup(np.array([1,0],dtype=np.float32))
    c.touch(j)
    c.insert(np.array([-1,0],dtype=np.float32),2,0)
    assert sorted(c.intent.tolist())==[0,2]


def test_no_threshold_when_everything_is_wrong():
    sims=np.linspace(0.6,1.0,500)
    dup=np.zeros(500,dtype=np.int64)
    assert learn_then_test(sims,dup,0.1) is None
