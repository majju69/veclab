import numpy as np
from veclab.pq import PQ


def make():
    rng=np.random.default_rng(2)
    x=rng.standard_normal((3000,16)).astype(np.float32)
    pq=PQ(16,4,nbits=4)
    pq.train(x,iters=5)
    return x,pq


def test_codebook_vectors_are_fixed_points():
    x,pq=make()
    codes=np.zeros((1,4),dtype=np.uint8)
    codes[0]=[1,2,3,4]
    v=pq.decode(codes)
    assert (pq.encode(v)==codes).all()


def test_adc_is_distance_to_reconstruction():
    x,pq=make()
    codes=pq.encode(x[:100])
    rec=pq.decode(codes)
    q=x[500]
    assert np.allclose(pq.adc(q,codes),((rec-q)**2).sum(1),rtol=1e-4,atol=1e-4)


def test_error_is_sum_over_subspaces():
    x,pq=make()
    rec=pq.decode(pq.encode(x))
    total=((x-rec)**2).sum()
    parts=0.0
    for j in range(4):
        parts+=((x[:,4*j:4*j+4]-rec[:,4*j:4*j+4])**2).sum()
    assert np.isclose(total,parts,rtol=1e-5)
