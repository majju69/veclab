#!/bin/sh
set -e
cd "$(dirname "$0")"
mkdir -p results logs
./build.sh
uv run python -m veclab.data
uv run python -m veclab.baseline > logs/baseline.log 2>&1
uv run python -m veclab.jl > logs/jl.log 2>&1
uv run python -m veclab.lsh > logs/lsh.log 2>&1
uv run python -m veclab.pq > logs/pq.log 2>&1
uv run python -m veclab.ivf > logs/ivf.log 2>&1
uv run python -m veclab.bench_hnsw > logs/hnsw.log 2>&1
uv run python -m veclab.filtered > logs/filtered.log 2>&1
uv run python -m veclab.rerank > logs/rerank.log 2>&1
uv run python -m veclab.qqp > logs/qqp.log 2>&1
uv run python -m veclab.cache > logs/cache.log 2>&1
uv run python -m veclab.figures
uv run python -m veclab.report
uv run pytest -q
echo all done
