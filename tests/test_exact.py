import faiss
import numpy as np
from veclab.exact import search

def test_matches_faiss():
    rng=np.random.default_rng(1)
    base=rng.standard_normal((2000,16)).astype(np.float32)
    q=rng.standard_normal((50,16)).astype(np.float32)
    ids,dist=search(base,q,5)
    index=faiss.IndexFlatL2(16)
    index.add(base)
    fd,fi=index.search(q,5)
    assert (ids==fi).all()
    assert np.allclose(dist,fd,rtol=1e-4,atol=1e-3)