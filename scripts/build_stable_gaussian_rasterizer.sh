#!/usr/bin/env bash
# Build alongside the stock renderer, in an experiment-specific Python path.
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
source_dir=${2:-"$project/submodules/diff-gaussian-rasterization"}
destination=$(realpath -m "${1:?specify a new Python package directory}")
revision=59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d
test ! -e "$destination"
test -f "$source_dir/third_party/glm/glm/glm.hpp"
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
git -C "$source_dir" archive "$revision" | tar -x -C "$build"
cd "$build"
git init -q
git apply "$project/gaussian_jscc/csrc/stable_raster/renderer.patch"
if [[ ! -f third_party/glm/glm/glm.hpp ]]; then
    mkdir -p third_party/glm
    cp -a "$source_dir/third_party/glm/glm" third_party/glm/
fi
python -m pip install --no-deps --no-build-isolation --target "$destination" .
