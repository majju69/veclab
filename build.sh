#!/bin/sh
set -e
cd "$(dirname "$0")"
PYINC=$(uv run python -c "import sysconfig; print(sysconfig.get_paths()['include'])")
PBINC=$(uv run python -c "import pybind11; print(pybind11.get_include())")
EXT=$(uv run python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
c++ -O3 -std=c++17 -fassociative-math -fno-signed-zeros -fno-trapping-math -shared -fPIC -undefined dynamic_lookup "-I$PYINC" "-I$PBINC" cpp/hnsw.cpp -o "veclab/_hnsw$EXT"
echo built veclab/_hnsw$EXT
