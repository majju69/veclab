import csv
import sys
import time
import numpy as np
from veclab.config import DATA,SEED

MODEL="sentence-transformers/all-MiniLM-L6-v2"
NPAIRS=100000


def find(parent,x):
    while parent[x]!=x:
        parent[x]=parent[parent[x]]
        x=parent[x]
    return x


def read_pairs():
    csv.field_size_limit(sys.maxsize)
    rows=[]
    with open(DATA/"quora_duplicate_questions.tsv",newline="",encoding="utf-8") as f:
        r=csv.reader(f,delimiter="\t")
        next(r)
        for row in r:
            if len(row)==6:
                rows.append((int(row[1]),int(row[2]),row[3],row[4],int(row[5])))
    return rows


def prepare():
    rows=read_pairs()
    rng=np.random.default_rng(SEED)
    pick=rng.choice(len(rows),NPAIRS,replace=False)
    text={}
    pairs=[]
    for i in np.sort(pick):
        a,b,qa,qb,dup=rows[i]
        text[a]=qa
        text[b]=qb
        pairs.append((a,b,dup))
    qids=sorted(text)
    pos={}
    for i in range(len(qids)):
        pos[qids[i]]=i
    parent=list(range(len(qids)))
    for a,b,dup in pairs:
        if dup==1:
            ra=find(parent,pos[a])
            rb=find(parent,pos[b])
            if ra!=rb:
                parent[ra]=rb
    comp=np.empty(len(qids),dtype=np.int64)
    for i in range(len(qids)):
        comp[i]=find(parent,i)
    _,comp=np.unique(comp,return_inverse=True)
    pa=np.empty((len(pairs),3),dtype=np.int64)
    for i in range(len(pairs)):
        a,b,dup=pairs[i]
        pa[i]=(pos[a],pos[b],dup)
    texts=[]
    for q in qids:
        texts.append(text[q])
    return texts,comp,pa


def embed(texts):
    import torch
    from sentence_transformers import SentenceTransformer
    device="cpu"
    if torch.backends.mps.is_available():
        device="mps"
    model=SentenceTransformer(MODEL,device=device)
    t=time.time()
    emb=model.encode(texts,batch_size=256,normalize_embeddings=True,show_progress_bar=False,convert_to_numpy=True)
    print(f"embedded {len(texts)} questions on {device} in {time.time()-t:.0f} s")
    return emb.astype(np.float16)


def load():
    path=DATA/"qqp_100k.npz"
    if not path.exists():
        texts,comp,pairs=prepare()
        emb=embed(texts)
        np.savez(path,emb=emb,comp=comp,pairs=pairs,texts=np.array(texts,dtype=object))
    z=np.load(path,allow_pickle=True)
    return z["emb"].astype(np.float32),z["comp"],z["pairs"],z["texts"]


def main():
    emb,comp,pairs,texts=load()
    sizes=np.bincount(comp)
    print(f"{len(pairs)} labelled pairs, {int(pairs[:,2].sum())} duplicates; {len(texts)} questions in {len(sizes)} intents")
    print(f"intent sizes: 1 -> {int((sizes==1).sum())}, 2 -> {int((sizes==2).sum())}, 3+ -> {int((sizes>=3).sum())}, largest {int(sizes.max())}")
    print(f"embeddings {emb.shape} float16 on disk")


if __name__=="__main__":
    main()
