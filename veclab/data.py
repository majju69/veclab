import sys
import time
import urllib.request
import h5py
import numpy as np
from veclab.config import DATA,FILES,SEED,URLS
from veclab.exact import search

def download(name):
    DATA.mkdir(exist_ok=True)
    path=DATA/FILES[name]
    if path.exists():
        print(f"{name}: already here ({path.stat().st_size/1e6:.0f} MB)")
        return path
    tmp=path.with_suffix(".part")
    start=time.time()
    req=urllib.request.Request(URLS[name],headers={"User-Agent":"veclab/0.1"})
    with urllib.request.urlopen(req) as r,open(tmp,"wb") as f:
        total=int(r.headers.get("Content-Length",0))
        done=0
        while True:
            chunk=r.read(1<<20)
            if not chunk:
                break
            f.write(chunk)
            done+=len(chunk)
            if done%(50<<20)<(1<<20):
                print(f"{name}: {done/1e6:.0f} / {total/1e6:.0f} MB",flush=True)
    tmp.rename(path)
    print(f"{name}: done in {time.time()-start:.0f} s")
    return path

def load(name):
    with h5py.File(DATA/FILES[name],"r") as f:
        base=np.asarray(f["train"],dtype=np.float32)
        queries=np.asarray(f["test"],dtype=np.float32)
        gt=np.asarray(f["neighbors"],dtype=np.int64)
    if name=="glove":
        base=normalize(base)
        queries=normalize(queries)
    return base,queries,gt

def normalize(x):
    n=np.linalg.norm(x,axis=1,keepdims=True)
    n[n==0]=1
    return (x/n).astype(np.float32)

def subset(name,n,part="test"):
    path=DATA/f"{name}_{n//1000}k.npz"
    if not path.exists():
        make_subset(name,n,path)
    z=np.load(path)
    if part=="test":
        return z["base"],z["queries"][:1000],z["gt"][:1000]
    return z["base"],z["queries"][1000:],z["gt"][1000:]

def make_subset(name,n,path):
    base,queries,_=load(name)
    if n<len(base):
        rng=np.random.default_rng(SEED)
        idx=np.sort(rng.choice(len(base),n,replace=False))
        base=base[idx]
    queries=queries[:2000]
    gt,_=search(base,queries,100)
    np.savez(path,base=base,queries=queries,gt=gt)

def main():
    for name in sys.argv[1:] or ["sift","glove","qqp"]:
        download(name)
    for name in ["sift","glove"]:
        base,queries,gt=load(name)
        print(f"{name}: base {base.shape} queries {queries.shape} gt {gt.shape} dtype {base.dtype}")

if __name__=="__main__":
    main()