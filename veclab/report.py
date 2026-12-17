import json
from veclab.config import ROOT,RESULTS


def load(name):
    return json.loads((RESULTS/name).read_text())


def table(head,rows):
    out="| "+" | ".join(head)+" |\n|"+"---|"*len(head)+"\n"
    for r in rows:
        cells=[]
        for c in r:
            cells.append(str(c))
        out+="| "+" | ".join(cells)+" |\n"
    return out


def main():
    base=load("baseline.json")
    jl=load("jl.json")
    lsh=load("lsh.json")
    pq=load("pq.json")
    ivf=load("ivf.json")
    hn=load("hnsw.json")
    fl=load("filtered.json")
    rr=load("rerank.json")
    ca=load("cache.json")
    m=hn["million"]
    s=[]
    s.append("# veclab: models and measurements for vector search, quantization and semantic caching\n")
    s.append("A technical report. Every number below is produced by the scripts in this repository (`run_all.sh`), on an Apple M4 laptop, one thread unless stated.\n")
    s.append("## 1. Setup\n")
    s.append("- **Data.** SIFT-1M (128-d, L2) and GloVe-100 (angular, normalised) from ann-benchmarks, with their ground truth; a fixed random 100k subset of each for the sweeps (exact top-100 recomputed); Quora Question Pairs (100k labelled pairs) embedded with all-MiniLM-L6-v2 for the cache study.\n")
    s.append("- **Metric.** recall@10 = |found ∩ true top-10| / 10, averaged over queries. Calibration queries (ann-benchmarks test queries 1000–1999) are never used for test numbers (queries 0–999).\n")
    s.append(f"- **Exact baseline.** faiss IndexFlatL2: {base['faiss_flat']['qps']} queries/s on SIFT-1M (multi-threaded BLAS), {base['bytes_per_vector']} bytes per vector. Recall is {base['faiss_flat']['recall']} rather than 1 because SIFT has tied distances.\n")
    s.append("## 2. Random projections: the bound is honest, and useless at d = 128\n")
    s.append("**Proposition 1 (Dasgupta–Gupta).** For a Gaussian map f(x) = Gx/√k and a fixed pair u, v: P(‖f(u)−f(v)‖² ∉ [(1−ε), (1+ε)]·‖u−v‖²) ≤ 2·exp(−k(ε²/2 − ε³/3)/2).\n")
    s.append("*Proof sketch.* ‖G(u−v)‖²/‖u−v‖² is a χ²_k variable; apply the Chernoff method to its moment generating function on each tail.\n")
    rows=[]
    for r in jl["pairs"]:
        rows.append((r["k"],r["eps"],r["bad"],r["bound"]))
    s.append(table(["k","ε","measured share outside","bound"],rows))
    kn=jl["k_needed"]
    s.append(f"\nThe union bound over all n(n−1)/2 pairs asks for k ≥ 4 ln n/(ε²/2 − ε³/3): for n = 1000 that is {kn['0.1']} at ε = 0.1 and {kn['0.5']} at ε = 0.5, both above d = 128. Searching in the projected space confirms it:\n")
    rows=[]
    for r in jl["recall"]:
        rows.append((r["k"],r["recall"],r["rerank100"]))
    s.append(table(["k","recall@10 in k dims","rerank top-100 exactly"],rows))
    s.append("\n**Finding.** At embedding dimensions JL does not compress with a guarantee; the gain comes from quantization (§4).\n")
    s.append("## 3. SimHash LSH: a recall model that predicts within two points\n")
    s.append("**Proposition 2 (Charikar).** For a random hyperplane r ~ N(0, I), P(sign⟨r,x⟩ = sign⟨r,y⟩) = 1 − θ(x,y)/π.\n")
    s.append("*Proof.* Project r onto the plane spanned by x and y; its direction is uniform on the circle, and the signs differ exactly when that direction falls in one of two arcs of total angle 2θ out of 2π.\n")
    rows=[]
    for r in lsh["collision"]:
        rows.append((r["theta"],r["measured"],r["theory"],r["pairs"]))
    s.append(table(["mean θ","bits equal (256 planes)","1 − θ/π","pairs"],rows))
    s.append("\nWith b bits a table and L tables, a neighbour at angle θ is a candidate with probability 1 − (1 − p^b)^L, p = 1 − θ/π. Averaging over each query's true top-10 predicts recall:\n")
    rows=[]
    for r in lsh["tables"]:
        rows.append((r["b"],r["L"],r["predicted"],r["recall"],f"{100*r['scanned']:.1f}%"))
    s.append(table(["b","L","predicted recall","measured","share of base scanned"],rows))
    s.append("\n**Finding.** The model is accurate, and it shows why graph indexes win on GloVe: LSH must scan 20–40% of the data for 0.8–0.95 recall.\n")
    s.append("## 4. Product quantization: error decomposes, ADC beats SDC\n")
    s.append("**Proposition 3.** Split x into M blocks x = (x¹,…,x^M) and quantize each block on its own. Then ‖x − q(x)‖² = Σ_j ‖x^j − q_j(x^j)‖², and the asymmetric distance d̂(q,x) = ‖q − q(x)‖ satisfies |d̂ − d| ≤ ‖x − q(x)‖.\n")
    s.append("*Proof.* The blocks occupy disjoint coordinates, so squared norms add (Pythagoras). The bound is the triangle inequality. Symmetric distance (SDC) also quantizes the query, so its error bound is ‖x − q(x)‖ + ‖q − q(q)‖.\n")
    rows=[]
    for r in pq:
        rows.append((r["m"],r["bytes"],r["mse"],r["sum_of_parts"],r["adc"],r["sdc"],r["adc_rerank100"],
                     r["faiss_pq"]))
    s.append(table(["M","bytes","MSE","Σ block MSE","ADC","SDC","ADC + rerank 100","faiss IndexPQ"],rows))
    s.append("\nThe from-scratch implementation matches faiss to within 0.01 recall at every M.\n")
    s.append("## 5. IVF: recall is a cell-rank probability\n")
    s.append("**Proposition 4.** IVF-Flat with nprobe cells finds a true neighbour exactly when that neighbour's cell is among the query's nprobe nearest centroids, so recall@10(nprobe) = P(rank of the neighbour's cell < nprobe). The expected number of vectors scanned at nprobe = 1, for queries distributed like the data, is n·Σ_c (n_c/n)² = (n/nlist)·I, with I = nlist·Σ_c (n_c/n)² ≥ 1 the imbalance factor.\n")
    s.append(f"Estimated on 1,000 calibration queries, applied to 1,000 test queries (nlist = {ivf['nlist']}, I = {ivf['imbalance']}):\n")
    rows=[]
    for r in ivf["rows"]:
        rows.append((r["nprobe"],r["predicted"],r["ivf_flat"],r["faiss_ivf_flat"],r["ivf_pq"],
                     r["ivf_pq_rerank100"],r["scanned"],r["scanned_imbalance"]))
    s.append(table(["nprobe","predicted recall","measured","faiss","IVF-PQ16","+ rerank 100","scanned",
                    "(n/nlist)·nprobe·I"],rows))
    s.append("\n**Finding.** The calibration estimate is within 0.011 of the measured recall at every nprobe; the imbalance factor corrects the naive scan-cost estimate from 391 to 458 (measured 463).\n")
    s.append("## 6. HNSW: a C++ implementation on par with hnswlib and faiss\n")
    s.append("The index is a pure-Python reference (`veclab/hnsw.py`) and a C++17 port behind pybind11 (`cpp/hnsw.cpp`): level ℓ with P(ℓ ≥ L) = M^−L, greedy descent on upper layers, best-first search with a dynamic list of size ef on layer 0, and the neighbour-selection heuristic of Malkov and Yashunin.\n")
    rows=[]
    for r in hn["spec"]["rows"]:
        rows.append((r["ef"],r["python"],r["cpp"]))
    s.append(table(["ef","Python recall","C++ recall"],rows))
    s.append(f"\n10k build: Python {hn['spec']['build_python_s']} s, C++ {hn['spec']['build_cpp_s']} s.\n")
    s.append(f"\n**SIFT-1M, M = 16, efConstruction = 200, one thread.** Build: ours {m['build_s']['ours']} s, hnswlib {m['build_s']['hnswlib']} s, faiss {m['build_s']['faiss']} s.\n\n")
    rows=[]
    for i in range(len(m["ours"])):
        a=m["ours"][i]
        b=m["hnswlib"][i]
        c=m["faiss"][i]
        rows.append((a["ef"],f"{a['recall']} / {a['qps']:.0f}",f"{b['recall']} / {b['qps']:.0f}",
                     f"{c['recall']} / {c['qps']:.0f}",a["ndist"]))
    s.append(table(["ef","ours: recall / QPS","hnswlib","faiss","ours: distances per query"],rows))
    sc=hn["scaling"]
    s.append(f"\n**Scaling.** At ef = 64, distance computations per query fit {sc['a']:.0f} + {sc['b']:.0f}·ln n (R² = {sc['r2']}) for n from 10k to 300k, against n for brute force. Recall at fixed ef falls slowly with n, so fixed recall costs slightly more than ln n.\n")
    s.append("![HNSW Pareto](figs/hnsw_pareto.png)\n")
    s.append("## 7. Filtered search and deletes\n")
    f=fl["filters"]
    rows=[]
    for r in f["rows"]:
        rows.append((r["s"],f"{r['pre']['recall']} / {r['pre']['ndist']:.0f}",
                     f"{r['post']['recall']} (fetch {r['post']['k_fetched']})",
                     f"{r['in_graph']['recall']} / {r['in_graph']['ndist']:.0f}"))
    s.append(table(["selectivity s","pre-filter: recall / distances","post-filter recall",
                    "in-graph: recall / distances"],rows))
    s.append(f"\n**Cost model.** If the graph search must expand ef allowed nodes and allowed nodes are spread at random, it visits about ef/s nodes: cost c/s (model A, c = {f['c0']:.0f} fitted at s = 0.5). Measured cost grows more slowly, as c·s^−a with a = {f['a']} (model B), because the dynamic list fills with allowed nodes before the search has to cover the graph. Pre-filtering costs s·n, so the two cross at s* = (c/n)^(1/(1+a)) = {f['crossover_B']} (model A says {f['crossover_A']}). Rule: below a few per cent selectivity, scan the allowed set; above, search the graph.\n")
    rows=[]
    for r in fl["deletes"]:
        rows.append((f"{int(100*r['f'])}%",f"{r['tombstone']['recall']} / {r['tombstone']['ndist']:.0f}",
                     f"{r['hard_delete']['recall']} / {r['hard_delete']['ndist']:.0f}",
                     f"{r['rebuild']['recall']} / {r['rebuild']['ndist']:.0f}"))
    s.append(table(["deleted","tombstones: recall / distances","hard delete, no repair","rebuild"],rows))
    s.append("\n**Finding.** Tombstones keep recall (the graph is intact) but pay for dead nodes; removing edges without repair loses recall as the graph thins. This is the case for periodic consolidation (FreshDiskANN).\n")
    s.append("## 8. Certified reranking of quantized search\n")
    s.append("**Proposition 5.** Store with each vector its reconstruction error e(y) = ‖y − ŷ‖. Rank by d̂(y) = ‖q − ŷ‖, rerank the top R exactly, and let D_k be the k-th smallest exact distance among them. If min over the other vectors of d̂(y) − e(y) is at least D_k, the reranked top-k is an exact top-k.\n")
    s.append("*Proof.* For y outside the top R, d(y) ≥ d̂(y) − e(y) by the triangle inequality, which is ≥ D_k by assumption; so no outside vector is closer than the k-th result. The check costs one pass over the stored d̂ − e. The algorithm doubles R until it certifies or reaches R = 1000.\n")
    rows=[]
    for r in rr:
        fr=r["fixed_rerank"]
        rows.append((r["name"],r["bytes"],r["eps_median"],r["eps_max"],r["global_gap_ok"],
                     f"{fr['10']} / {fr['50']} / {fr['100']}",
                     f"{100*r['certified_share']:.0f}%",r["mean_rerank"],r["recall_certified"]))
    s.append(table(["code","bytes (incl. e)","median e","max e","share with gap > 2·max e","recall, R = 10/50/100",
                    "certified","mean R","recall when certified"],rows))
    s.append("\n**Finding.** A single global ε (the classical margin argument: top-k is preserved when d_(k+1) − d_(k) > 2ε) certifies no query at all. Per-vector errors certify every int8 query at a mean rerank depth of 18, but only 13% (PQ32) and 1% (PQ16) of PQ queries: worst-case bounds are too loose for coarse codes, which motivates probabilistic error bounds such as RaBitQ's.\n")
    s.append("## 9. Semantic caching\n")
    s.append("**Threshold with a guarantee.** A cache hit at similarity ≥ τ is *false* if the two questions are not duplicates. For each τ on a fixed grid from 0.99 downwards, Hoeffding gives an upper confidence bound F̂(τ) + √(ln(1/δ)/(2n_τ)) on the false-hit rate among pairs above τ. Testing τ in that fixed order and stopping at the first failure (fixed-sequence testing, as in Learn-then-Test) controls the chance of any wrong certification at δ = 0.05. Calibrated on one half of the QQP intents, tested on the other half:\n")
    rows=[]
    for r in ca["thresholds"]:
        if r["tau"] is None:
            rows.append((r["alpha"],"none certified","","",""))
        else:
            rows.append((r["alpha"],r["tau"],r["test_false_hit"],r["test_dup_recall"],r["test_hits"]))
    s.append(table(["target false-hit rate","τ","test false-hit rate","duplicates caught","hits"],rows))
    s.append("\n**Hit-rate model.** Requests pick intent i with Zipf probability p_i and a random paraphrase of it. Under LRU with capacity C, the Che approximation gives the characteristic time T solving Σ_i (1 − e^(−p_i T)) = C, and intent i is cached with probability 1 − e^(−p_i T). A cached intent answers a fresh paraphrase with probability h_i, the share of its paraphrase pairs with similarity ≥ τ. Predicted hit rate: Σ_i p_i h_i (1 − e^(−p_i T)). Against an LRU simulation (40,000 requests, the second half counted):\n")
    rows=[]
    for r in ca["model"]:
        rows.append((r["s"],r["capacity"],r["predicted"],r["hit"],r["false_hit"]))
    s.append(table(["Zipf s","capacity","predicted","simulated","false hits"],rows))
    s.append("\n![cache model](figs/cache_model.png)\n")
    s.append("\n**Cost and quality.** On the intents with two or more paraphrases (capacity 1000; assumed costs: 20 ms for embedding and search, 1,500 ms and $0.002 per LLM call):\n")
    rows=[]
    for r in ca["sweep"]:
        rows.append((r["tau"],r["hit"],r["false_hit"],r["ms"],r["usd_per_1k"]))
    s.append(table(["τ","hit rate","false hits among hits","mean latency (ms)","$ per 1k requests"],rows))
    t=ca["tenants"]
    s.append(f"\n**Tenants.** Four tenants with their own Zipf popularity over one intent pool, 2,000 entries in all: a shared cache hits {t['shared']['hit']} but {100*t['shared']['cross_tenant']:.1f}% of its hits are answers created by another tenant; four private partitions of 500 hit {t['partitioned']['hit']} with no cross-tenant answers. Isolation costs {100*(t['shared']['hit']-t['partitioned']['hit']):.1f} points of hit rate here.\n")
    s.append("\n**Finding.** The false-hit rate depends on the query distribution: 19% at τ = 0.80 on QQP's hard pairs, under 1% in a Zipf stream. A threshold certified on hard pairs is conservative for live traffic, and the certification should be redone on logged traffic.\n")
    s.append("## 10. Trade-offs in one table (SIFT, recall@10)\n")
    best=None
    for r in m["ours"]:
        if r["recall"]>=0.95 and best is None:
            best=r
    p16=None
    for r in pq:
        if r["m"]==16:
            p16=r
    rows=[("exact (faiss flat)",512,base["faiss_flat"]["recall"],f"{base['faiss_flat']['qps']:.0f} (multi-thread)"),
          ("HNSW, ours, ef = 64",f"512 + graph",best["recall"],f"{best['qps']:.0f}"),
          ("PQ16 scan + rerank 100",16,p16["adc_rerank100"],"scan cost n·M lookups"),
          ("IVF-PQ16, nprobe 16, rerank 100",16,ivf["rows"][4]["ivf_pq_rerank100"],
           f"{ivf['rows'][4]['scanned']:.0f} codes scanned"),
          ("int8 + certified rerank",132,rr[0]["recall_all"],f"mean rerank {rr[0]['mean_rerank']}")]
    s.append(table(["method","bytes per vector","recall@10","speed"],rows))
    s.append("\n## 11. Limits and next steps\n")
    s.append("- Probabilistic error bounds for PQ codes (RaBitQ-style), to make certified reranking work below 1 byte per dimension.\n")
    s.append("- In-graph filtering with correlated filters (labels clustered in space), where the random-label model B breaks.\n")
    s.append("- Delete repair (FreshDiskANN's local re-pruning) instead of rebuild.\n")
    s.append("- Re-certify cache thresholds on real query logs; per-tenant thresholds.\n")
    text="\n".join(s)
    (ROOT/"docs"/"report.md").write_text(text)
    print(f"wrote docs/report.md ({len(text.split())} words)")


if __name__=="__main__":
    main()
