import json
import math
import matplotlib.pyplot as plt
from veclab.config import RESULTS
from veclab.plots import save


def load(name):
    return json.loads((RESULTS/name).read_text())


def jl():
    out=load("jl.json")
    fig,ax=plt.subplots(figsize=(5,3.6))
    for eps in [0.1,0.3,0.5]:
        ks=[]
        bad=[]
        bound=[]
        for r in out["pairs"]:
            if r["eps"]==eps:
                ks.append(r["k"])
                bad.append(r["bad"])
                bound.append(r["bound"])
        line,=ax.plot(ks,bad,marker="o",label=f"measured, eps={eps}")
        ax.plot(ks,bound,linestyle="--",color=line.get_color(),label=f"bound, eps={eps}")
    ax.set_xscale("log",base=2)
    ax.set_xlabel("projected dimension k")
    ax.set_ylabel("share of pairs outside 1±eps")
    ax.set_title("JL on SIFT: measured vs tail bound")
    ax.legend(fontsize=7)
    save(fig,"jl.png")


def lsh():
    out=load("lsh.json")
    fig,ax=plt.subplots(figsize=(4.4,3.6))
    xs=[]
    ys=[]
    for r in out["tables"]:
        xs.append(r["predicted"])
        ys.append(r["recall"])
        ax.annotate(f"b={r['b']},L={r['L']}",(r["predicted"],r["recall"]),fontsize=7)
    ax.scatter(xs,ys)
    ax.plot([0,1],[0,1],color="grey",linewidth=1)
    ax.set_xlabel("predicted recall@10")
    ax.set_ylabel("measured recall@10")
    ax.set_title("SimHash LSH on GloVe")
    save(fig,"lsh.png")


def pq():
    out=load("pq.json")
    fig,ax=plt.subplots(figsize=(5,3.6))
    for key,label in [("adc","PQ, ADC"),("sdc","PQ, SDC"),("adc_rerank100","PQ, ADC + rerank 100"),
                      ("faiss_pq","faiss IndexPQ")]:
        xs=[]
        ys=[]
        for r in out:
            xs.append(r["bytes"])
            ys.append(r[key])
        ax.plot(xs,ys,marker="o",label=label)
    ax.set_xscale("log",base=2)
    ax.set_xlabel("bytes per vector")
    ax.set_ylabel("recall@10")
    ax.set_title("Product quantization on SIFT-100k")
    ax.legend(fontsize=7)
    save(fig,"pq.png")


def ivf():
    out=load("ivf.json")
    fig,ax=plt.subplots(figsize=(5,3.6))
    for key,label in [("predicted","predicted from calibration queries"),("ivf_flat","IVF-Flat measured"),
                      ("ivf_pq","IVF-PQ16"),("ivf_pq_rerank100","IVF-PQ16 + rerank 100")]:
        xs=[]
        ys=[]
        for r in out["rows"]:
            xs.append(r["nprobe"])
            ys.append(r[key])
        ax.plot(xs,ys,marker="o",label=label)
    ax.set_xscale("log",base=2)
    ax.set_xlabel("nprobe")
    ax.set_ylabel("recall@10")
    ax.set_title(f"IVF, nlist={out['nlist']}, SIFT-100k")
    ax.legend(fontsize=7)
    save(fig,"ivf.png")


def scaling():
    out=load("hnsw.json")["scaling"]
    fig,ax=plt.subplots(figsize=(4.6,3.6))
    xs=[]
    ys=[]
    for r in out["rows"]:
        xs.append(math.log(r["n"]))
        ys.append(r["ndist"])
    ax.scatter(xs,ys,label="measured (ef=64)")
    fit=[]
    for x in xs:
        fit.append(out["a"]+out["b"]*x)
    ax.plot(xs,fit,color="grey",label=f"{out['a']:.0f} + {out['b']:.0f} ln n")
    ax.set_xlabel("ln n")
    ax.set_ylabel("distance computations per query")
    ax.set_title("HNSW search cost grows like ln n")
    ax.legend(fontsize=7)
    save(fig,"hnsw_scaling.png")


def filtered():
    out=load("filtered.json")
    f=out["filters"]
    fig,ax=plt.subplots(figsize=(5,3.6))
    s=[]
    pre=[]
    ing=[]
    ma=[]
    mb=[]
    for r in f["rows"]:
        s.append(r["s"])
        pre.append(r["pre"]["ndist"])
        ing.append(r["in_graph"]["ndist"])
        ma.append(f["c0"]/r["s"])
        mb.append(f["c"]*r["s"]**(-f["a"]))
    ax.plot(s,pre,marker="o",label="pre-filter: s*n")
    ax.plot(s,ing,marker="o",label="in-graph, measured")
    ax.plot(s,ma,linestyle="--",label="model A: c/s")
    ax.plot(s,mb,linestyle=":",label=f"model B: c*s^-{f['a']:.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("filter selectivity s")
    ax.set_ylabel("distances per query")
    ax.set_title("Filtered search cost, SIFT-100k")
    ax.legend(fontsize=7)
    save(fig,"filtered.png")
    fig,ax=plt.subplots(figsize=(4.6,3.6))
    for key,label in [("tombstone","tombstones"),("hard_delete","hard delete, no repair"),("rebuild","rebuild")]:
        xs=[]
        ys=[]
        for r in out["deletes"]:
            xs.append(r["f"])
            ys.append(r[key]["recall"])
        ax.plot(xs,ys,marker="o",label=label)
    ax.set_xlabel("share of points deleted")
    ax.set_ylabel("recall@10 (ef=64)")
    ax.set_title("Deletes in HNSW")
    ax.legend(fontsize=7)
    save(fig,"deletes.png")


def main():
    jl()
    lsh()
    pq()
    ivf()
    scaling()
    filtered()


if __name__=="__main__":
    main()
