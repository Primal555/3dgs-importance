#!/usr/bin/env bash
# 为当前可见的训练卡编译掩码渲染器，独立安装，保留其他 GPU 的已有环境。
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
source_dir=$(realpath "${2:-"$project/submodules/mask-diff-gaussian-rasterization"}")
destination=$(realpath -m "${1:?请指定新的独立安装目录}")
revision=540dc11ef44c64f4c55fb894b3a4879de0cebfe7
test ! -e "$destination"
test -f "$source_dir/third_party/glm/glm/glm.hpp"
arch=$(python -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())')
export TORCH_CUDA_ARCH_LIST="$arch"
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
git -C "$source_dir" archive "$revision" | tar -x -C "$build"
cd "$build"
if [[ ! -f third_party/glm/glm/glm.hpp ]]; then
    mkdir -p third_party/glm
    cp -a "$source_dir/third_party/glm/glm" third_party/glm/
fi
python setup.py build_ext --inplace
mkdir -p "$(dirname "$destination")"
mkdir "$destination"
cp -a mask_diff_gaussian_rasterization "$destination/"
printf 'CUDA %s 已编译完成，运行实验前执行以下命令。\n' "$arch"
printf 'export PYTHONPATH=%q:"${PYTHONPATH:-}"\n' "$destination"
