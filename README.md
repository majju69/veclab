# veclab

Mathematical models for the parts of an agent's memory stack that decide cost and latency: approximate nearest-neighbour
search, vector compression, filtered and streaming indexes, and semantic caching. Each model is checked against a
measurement on real data (SIFT-1M, GloVe-100, Quora Question Pairs).

The full write-up, with propositions, proofs and every table, is [docs/report.md](docs/report.md).

## Results

| Question | Model | Measured |
|---|---|---|
| Does random projection compress 128-d vectors with a guarantee? | JL needs k ≥ 332 at ε = 0.5 for 1,000 points | no: recall@10 is 0.38 at k = 64 |
| SimHash LSH recall for b bits, L tables | 1 − (1 − p^b)^L, p = 1 − θ/π | within 0.016 of measured on GloVe |
| PQ from scratch vs faiss | error splits over sub-blocks | within 0.01 recall of faiss IndexPQ at every M |
| IVF recall at nprobe | P(true neighbour's cell ranks < nprobe), from calibration queries | within 0.011 at every nprobe |
| HNSW in C++ (pybind11), SIFT-1M, 1 thread | search cost ≈ a + b·ln n (R² 0.99) | 0.957 recall@10 at 8,100 QPS (hnswlib 0.960 at 6,500) |
| Filtered search: graph or scan? | in-graph cost c·s^−0.63 vs scan s·n | crossover near 7% selectivity |
| Can quantized search be made exact? | certified reranking with per-vector error bounds | int8: 100% of queries certified, mean rerank depth 18 |
| Semantic cache threshold | fixed-sequence Hoeffding test, δ = 0.05 | target 10% false hits → 7.7% on held-out intents |
| Semantic cache hit rate | Che approximation × paraphrase match rate | within 0.024 of an LRU simulation |

![HNSW on SIFT-1M](docs/figs/hnsw_pareto.png)

## Run it

Needs macOS or Linux, a C++17 compiler, [uv](https://docs.astral.sh/uv/) and about 2 GB of disk.

```sh
./build.sh          # compiles cpp/hnsw.cpp into veclab/_hnsw
uv run pytest -q    # 12 tests
./run_all.sh        # downloads the data, runs every experiment (about 30 min on an M4), writes results/ and docs/
```

## Layout

| Path | What it is |
|---|---|
| `veclab/exact.py`, `metrics.py`, `data.py` | brute-force search, recall@k, dataset download and subsets |
| `veclab/jl.py`, `lsh.py` | random projections and SimHash LSH with their recall models |
| `veclab/kmeans.py`, `pq.py`, `ivf.py` | k-means, product quantization (ADC/SDC), IVF and IVF-PQ |
| `veclab/hnsw.py`, `cpp/hnsw.cpp` | HNSW in Python (reference) and C++ (labels, tombstones, hard deletes) |
| `veclab/bench_hnsw.py`, `filtered.py` | benchmarks against hnswlib and faiss; filtered search and deletes |
| `veclab/rerank.py` | int8 and PQ codes with certified exact reranking |
| `veclab/qqp.py`, `cache.py` | Quora pairs, MiniLM embeddings, threshold certification, LRU cache model and simulation |
| `veclab/figures.py`, `report.py` | plots and the report, generated from `results/*.json` |

## Data

SIFT-1M and GloVe-100 come from [ann-benchmarks](https://ann-benchmarks.com/) (HDF5 with ground truth). Quora Question
Pairs is Quora's public release; only a 100k-pair sample is used and no text is redistributed here.
