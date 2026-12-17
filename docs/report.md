# veclab: models and measurements for vector search, quantization and semantic caching

A technical report. Every number below is produced by the scripts in this repository (`run_all.sh`), on an Apple M4 laptop, one thread unless stated.

## 1. Setup

- **Data.** SIFT-1M (128-d, L2) and GloVe-100 (angular, normalised) from ann-benchmarks, with their ground truth; a fixed random 100k subset of each for the sweeps (exact top-100 recomputed); Quora Question Pairs (100k labelled pairs) embedded with all-MiniLM-L6-v2 for the cache study.

- **Metric.** recall@10 = |found ∩ true top-10| / 10, averaged over queries. Calibration queries (ann-benchmarks test queries 1000–1999) are never used for test numbers (queries 0–999).

- **Exact baseline.** faiss IndexFlatL2: 3812.8 queries/s on SIFT-1M (multi-threaded BLAS), 512 bytes per vector. Recall is 0.99935 rather than 1 because SIFT has tied distances.

## 2. Random projections: the bound is honest, and useless at d = 128

**Proposition 1 (Dasgupta–Gupta).** For a Gaussian map f(x) = Gx/√k and a fixed pair u, v: P(‖f(u)−f(v)‖² ∉ [(1−ε), (1+ε)]·‖u−v‖²) ≤ 2·exp(−k(ε²/2 − ε³/3)/2).

*Proof sketch.* ‖G(u−v)‖²/‖u−v‖² is a χ²_k variable; apply the Chernoff method to its moment generating function on each tail.

| k | ε | measured share outside | bound |
|---|---|---|---|
| 8 | 0.1 | 0.8534 | 1.0 |
| 8 | 0.3 | 0.5654 | 1.0 |
| 8 | 0.5 | 0.3002 | 1.0 |
| 16 | 0.1 | 0.7497 | 1.0 |
| 16 | 0.3 | 0.3261 | 1.0 |
| 16 | 0.5 | 0.0982 | 1.0 |
| 32 | 0.1 | 0.6889 | 1.0 |
| 32 | 0.3 | 0.2036 | 1.0 |
| 32 | 0.5 | 0.0265 | 0.5272 |
| 64 | 0.1 | 0.5793 | 1.0 |
| 64 | 0.3 | 0.089 | 0.632 |
| 64 | 0.5 | 0.0057 | 0.139 |
| 128 | 0.1 | 0.4754 | 1.0 |
| 128 | 0.3 | 0.0126 | 0.1997 |
| 128 | 0.5 | 0.0 | 0.0097 |


The union bound over all n(n−1)/2 pairs asks for k ≥ 4 ln n/(ε²/2 − ε³/3): for n = 1000 that is 5921 at ε = 0.1 and 332 at ε = 0.5, both above d = 128. Searching in the projected space confirms it:

| k | recall@10 in k dims | rerank top-100 exactly |
|---|---|---|
| 8 | 0.0286 | 0.1357 |
| 16 | 0.1034 | 0.3616 |
| 32 | 0.2253 | 0.6287 |
| 64 | 0.3821 | 0.8396 |


**Finding.** At embedding dimensions JL does not compress with a guarantee; the gain comes from quantization (§4).

## 3. SimHash LSH: a recall model that predicts within two points

**Proposition 2 (Charikar).** For a random hyperplane r ~ N(0, I), P(sign⟨r,x⟩ = sign⟨r,y⟩) = 1 − θ(x,y)/π.

*Proof.* Project r onto the plane spanned by x and y; its direction is uniform on the circle, and the signs differ exactly when that direction falls in one of two arcs of total angle 2θ out of 2π.

| mean θ | bits equal (256 planes) | 1 − θ/π | pairs |
|---|---|---|---|
| 0.71 | 0.7733 | 0.774 | 2011 |
| 1.056 | 0.6621 | 0.6638 | 93088 |
| 1.364 | 0.5635 | 0.5657 | 21994 |
| 1.636 | 0.4792 | 0.4794 | 2895 |


With b bits a table and L tables, a neighbour at angle θ is a candidate with probability 1 − (1 − p^b)^L, p = 1 − θ/π. Averaging over each query's true top-10 predicts recall:

| b | L | predicted recall | measured | share of base scanned |
|---|---|---|---|---|
| 4 | 8 | 0.8633 | 0.8787 | 54.2% |
| 6 | 16 | 0.8237 | 0.8132 | 33.3% |
| 8 | 32 | 0.7921 | 0.8063 | 22.9% |
| 8 | 64 | 0.9457 | 0.9492 | 38.0% |
| 10 | 64 | 0.7641 | 0.7623 | 13.9% |


**Finding.** The model is accurate, and it shows why graph indexes win on GloVe: LSH must scan 20–40% of the data for 0.8–0.95 recall.

## 4. Product quantization: error decomposes, ADC beats SDC

**Proposition 3.** Split x into M blocks x = (x¹,…,x^M) and quantize each block on its own. Then ‖x − q(x)‖² = Σ_j ‖x^j − q_j(x^j)‖², and the asymmetric distance d̂(q,x) = ‖q − q(x)‖ satisfies |d̂ − d| ≤ ‖x − q(x)‖.

*Proof.* The blocks occupy disjoint coordinates, so squared norms add (Pythagoras). The bound is the triangle inequality. Symmetric distance (SDC) also quantizes the query, so its error bound is ‖x − q(x)‖ + ‖q − q(q)‖.

| M | bytes | MSE | Σ block MSE | ADC | SDC | ADC + rerank 100 | faiss IndexPQ |
|---|---|---|---|---|---|---|---|
| 4 | 4 | 39756.6 | 39756.6 | 0.1925 | 0.1218 | 0.6382 | 0.1972 |
| 8 | 8 | 24005.4 | 24005.4 | 0.4027 | 0.2754 | 0.8925 | 0.3963 |
| 16 | 16 | 10786.4 | 10786.4 | 0.6117 | 0.5066 | 0.9904 | 0.6085 |
| 32 | 32 | 4119.0 | 4119.0 | 0.7472 | 0.6717 | 0.9999 | 0.7484 |


The from-scratch implementation matches faiss to within 0.01 recall at every M.

## 5. IVF: recall is a cell-rank probability

**Proposition 4.** IVF-Flat with nprobe cells finds a true neighbour exactly when that neighbour's cell is among the query's nprobe nearest centroids, so recall@10(nprobe) = P(rank of the neighbour's cell < nprobe). The expected number of vectors scanned at nprobe = 1, for queries distributed like the data, is n·Σ_c (n_c/n)² = (n/nlist)·I, with I = nlist·Σ_c (n_c/n)² ≥ 1 the imbalance factor.

Estimated on 1,000 calibration queries, applied to 1,000 test queries (nlist = 256, I = 1.173):

| nprobe | predicted recall | measured | faiss | IVF-PQ16 | + rerank 100 | scanned | (n/nlist)·nprobe·I |
|---|---|---|---|---|---|---|---|
| 1 | 0.393 | 0.4039 | 0.4034 | 0.3417 | 0.4038 | 463.0 | 458.3 |
| 2 | 0.5752 | 0.5823 | 0.5809 | 0.4558 | 0.5821 | 919.7 | 916.6 |
| 4 | 0.7513 | 0.7559 | 0.7446 | 0.5388 | 0.7552 | 1823.4 | 1833.2 |
| 8 | 0.8883 | 0.8905 | 0.8838 | 0.5833 | 0.8879 | 3578.8 | 3666.4 |
| 16 | 0.9688 | 0.97 | 0.9651 | 0.6027 | 0.9648 | 7034.8 | 7332.9 |
| 32 | 0.9955 | 0.9957 | 0.9947 | 0.6088 | 0.9884 | 13729.6 | 14665.7 |
| 64 | 0.9999 | 0.9998 | 0.9998 | 0.609 | 0.9918 | 26405.2 | 29331.5 |


**Finding.** The calibration estimate is within 0.011 of the measured recall at every nprobe; the imbalance factor corrects the naive scan-cost estimate from 391 to 458 (measured 463).

## 6. HNSW: a C++ implementation on par with hnswlib and faiss

The index is a pure-Python reference (`veclab/hnsw.py`) and a C++17 port behind pybind11 (`cpp/hnsw.cpp`): level ℓ with P(ℓ ≥ L) = M^−L, greedy descent on upper layers, best-first search with a dynamic list of size ef on layer 0, and the neighbour-selection heuristic of Malkov and Yashunin.

| ef | Python recall | C++ recall |
|---|---|---|
| 10 | 0.8753 | 0.8703 |
| 20 | 0.965 | 0.9667 |
| 40 | 0.9937 | 0.9937 |
| 80 | 0.9997 | 0.9997 |


10k build: Python 13.8 s, C++ 0.56 s.


**SIFT-1M, M = 16, efConstruction = 200, one thread.** Build: ours 270.5 s, hnswlib 358.2 s, faiss 254.4 s.


| ef | ours: recall / QPS | hnswlib | faiss | ours: distances per query |
|---|---|---|---|---|
| 10 | 0.6824 / 29178 | 0.6852 / 23810 | 0.6987 / 33342 | 393.1 |
| 16 | 0.7791 / 22451 | 0.7835 / 17619 | 0.7926 / 22889 | 502.5 |
| 32 | 0.8913 / 13306 | 0.8884 / 11103 | 0.9009 / 14109 | 770.6 |
| 64 | 0.9572 / 8154 | 0.9598 / 6397 | 0.9633 / 9456 | 1269.6 |
| 128 | 0.9884 / 4520 | 0.989 / 3664 | 0.9904 / 4833 | 2195.1 |
| 256 | 0.9971 / 2454 | 0.9972 / 1936 | 0.9972 / 2623 | 3847.5 |


**Scaling.** At ef = 64, distance computations per query fit -408 + 129·ln n (R² = 0.99) for n from 10k to 300k, against n for brute force. Recall at fixed ef falls slowly with n, so fixed recall costs slightly more than ln n.

![HNSW Pareto](figs/hnsw_pareto.png)

## 7. Filtered search and deletes

| selectivity s | pre-filter: recall / distances | post-filter recall | in-graph: recall / distances |
|---|---|---|---|
| 0.5 | 0.9998 / 50000 | 0.9376 (fetch 40) | 0.9942 / 1833 |
| 0.1 | 0.9998 / 10000 | 0.9904 (fetch 200) | 0.9996 / 5850 |
| 0.02 | 1.0 / 2000 | 0.9992 (fetch 1000) | 1.0 / 16241 |
| 0.005 | 1.0 / 500 | 0.9992 (fetch 4000) | 1.0 / 33409 |


**Cost model.** If the graph search must expand ef allowed nodes and allowed nodes are spread at random, it visits about ef/s nodes: cost c/s (model A, c = 916 fitted at s = 0.5). Measured cost grows more slowly, as c·s^−a with a = 0.632 (model B), because the dynamic list fills with allowed nodes before the search has to cover the graph. Pre-filtering costs s·n, so the two cross at s* = (c/n)^(1/(1+a)) = 0.0689 (model A says 0.0957). Rule: below a few per cent selectivity, scan the allowed set; above, search the graph.

| deleted | tombstones: recall / distances | hard delete, no repair | rebuild |
|---|---|---|---|
| 10% | 0.987 / 1190 | 0.9752 / 998 | 0.985 / 1081 |
| 30% | 0.99 / 1433 | 0.9584 / 793 | 0.983 / 1048 |
| 50% | 0.9946 / 1850 | 0.9184 / 588 | 0.9882 / 1004 |


**Finding.** Tombstones keep recall (the graph is intact) but pay for dead nodes; removing edges without repair loses recall as the graph thins. This is the case for periodic consolidation (FreshDiskANN).

## 8. Certified reranking of quantized search

**Proposition 5.** Store with each vector its reconstruction error e(y) = ‖y − ŷ‖. Rank by d̂(y) = ‖q − ŷ‖, rerank the top R exactly, and let D_k be the k-th smallest exact distance among them. If min over the other vectors of d̂(y) − e(y) is at least D_k, the reranked top-k is an exact top-k.

*Proof.* For y outside the top R, d(y) ≥ d̂(y) − e(y) by the triangle inequality, which is ≥ D_k by assumption; so no outside vector is closer than the k-th result. The check costs one pass over the stored d̂ − e. The algorithm doubles R until it certifies or reaches R = 1000.

| code | bytes (incl. e) | median e | max e | share with gap > 2·max e | recall, R = 10/50/100 | certified | mean R | recall when certified |
|---|---|---|---|---|---|---|---|---|
| int8 | 132 | 1.9 | 41.0 | 0.0 | 0.9918 / 1.0 / 1.0 | 100% | 17.7 | 1.0 |
| PQ32 | 36 | 62.5 | 156.1 | 0.0 | 0.7428 / 0.9946 / 1.0 | 13% | 961.4 | 1.0 |
| PQ16 | 20 | 101.6 | 210.7 | 0.0 | 0.5988 / 0.9536 / 0.9884 | 1% | 998.6 | 1.0 |


**Finding.** A single global ε (the classical margin argument: top-k is preserved when d_(k+1) − d_(k) > 2ε) certifies no query at all. Per-vector errors certify every int8 query at a mean rerank depth of 18, but only 13% (PQ32) and 1% (PQ16) of PQ queries: worst-case bounds are too loose for coarse codes, which motivates probabilistic error bounds such as RaBitQ's.

## 9. Semantic caching

**Threshold with a guarantee.** A cache hit at similarity ≥ τ is *false* if the two questions are not duplicates. For each τ on a fixed grid from 0.99 downwards, Hoeffding gives an upper confidence bound F̂(τ) + √(ln(1/δ)/(2n_τ)) on the false-hit rate among pairs above τ. Testing τ in that fixed order and stopping at the first failure (fixed-sequence testing, as in Learn-then-Test) controls the chance of any wrong certification at δ = 0.05. Calibrated on one half of the QQP intents, tested on the other half:

| target false-hit rate | τ | test false-hit rate | duplicates caught | hits |
|---|---|---|---|---|
| 0.2 | 0.8 | 0.1946 | 0.7626 | 17195 |
| 0.1 | 0.945 | 0.077 | 0.233 | 4584 |
| 0.05 | none certified |  |  |  |


**Hit-rate model.** Requests pick intent i with Zipf probability p_i and a random paraphrase of it. Under LRU with capacity C, the Che approximation gives the characteristic time T solving Σ_i (1 − e^(−p_i T)) = C, and intent i is cached with probability 1 − e^(−p_i T). A cached intent answers a fresh paraphrase with probability h_i, the share of its paraphrase pairs with similarity ≥ τ. Predicted hit rate: Σ_i p_i h_i (1 − e^(−p_i T)). Against an LRU simulation (40,000 requests, the second half counted):

| Zipf s | capacity | predicted | simulated | false hits |
|---|---|---|---|---|
| 0.8 | 500 | 0.2513 | 0.2539 | 0.001 |
| 0.8 | 2000 | 0.4285 | 0.4392 | 0.0008 |
| 0.8 | 8000 | 0.701 | 0.7202 | 0.0019 |
| 1.0 | 500 | 0.5081 | 0.5309 | 0.0003 |
| 1.0 | 2000 | 0.663 | 0.6868 | 0.0 |
| 1.0 | 8000 | 0.8306 | 0.8488 | 0.0007 |
| 1.2 | 500 | 0.7636 | 0.7782 | 0.0001 |
| 1.2 | 2000 | 0.8549 | 0.8743 | 0.0001 |
| 1.2 | 8000 | 0.9268 | 0.9122 | 0.0002 |


![cache model](figs/cache_model.png)


**Cost and quality.** On the intents with two or more paraphrases (capacity 1000; assumed costs: 20 ms for embedding and search, 1,500 ms and $0.002 per LLM call):

| τ | hit rate | false hits among hits | mean latency (ms) | $ per 1k requests |
|---|---|---|---|---|
| 0.75 | 0.8134 | 0.0188 | 299.9 | 0.373 |
| 0.8 | 0.799 | 0.0094 | 321.5 | 0.402 |
| 0.85 | 0.7798 | 0.0037 | 350.3 | 0.44 |
| 0.9 | 0.7451 | 0.0025 | 402.4 | 0.51 |
| 0.95 | 0.7216 | 0.0003 | 437.6 | 0.557 |


**Tenants.** Four tenants with their own Zipf popularity over one intent pool, 2,000 entries in all: a shared cache hits 0.5691 but 7.0% of its hits are answers created by another tenant; four private partitions of 500 hit 0.5235 with no cross-tenant answers. Isolation costs 4.6 points of hit rate here.


**Finding.** The false-hit rate depends on the query distribution: 19% at τ = 0.80 on QQP's hard pairs, under 1% in a Zipf stream. A threshold certified on hard pairs is conservative for live traffic, and the certification should be redone on logged traffic.

## 10. Trade-offs in one table (SIFT, recall@10)

| method | bytes per vector | recall@10 | speed |
|---|---|---|---|
| exact (faiss flat) | 512 | 0.99935 | 3813 (multi-thread) |
| HNSW, ours, ef = 64 | 512 + graph | 0.9572 | 8154 |
| PQ16 scan + rerank 100 | 16 | 0.9904 | scan cost n·M lookups |
| IVF-PQ16, nprobe 16, rerank 100 | 16 | 0.9648 | 7035 codes scanned |
| int8 + certified rerank | 132 | 1.0 | mean rerank 17.7 |


## 11. Limits and next steps

- Probabilistic error bounds for PQ codes (RaBitQ-style), to make certified reranking work below 1 byte per dimension.

- In-graph filtering with correlated filters (labels clustered in space), where the random-label model B breaks.

- Delete repair (FreshDiskANN's local re-pruning) instead of rebuild.

- Re-certify cache thresholds on real query logs; per-tenant thresholds.
