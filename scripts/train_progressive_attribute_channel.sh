#!/usr/bin/env bash
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES}"
SEMANTIC="${1:?Usage: train_progressive_attribute_channel.sh SEMANTIC_FINAL_PT NEW_OUT [options]}"
OUT="${2:?Usage: train_progressive_attribute_channel.sh SEMANTIC_FINAL_PT NEW_OUT [options]}"
shift 2
INIT=()
if [[ "${RESUME:-0}" == 1 ]]; then INIT=(--resume); fi
echo "GPU $CUDA_VISIBLE_DEVICES | frozen semantic checkpoint $SEMANTIC | output $OUT"
case " $* " in
  *" --attribute-context "*)
    echo '保留接收端逐点和邻域码字修复。按属性训练双向邻域恢复，冻结语义两端。'
    echo '每个场景、每种信道条件各保留原单档步数，每四次额外加入一次缺邻居或混档更新。'
    ;;
  *" --q1-shape-supervision "*)
    echo 'Train q1 at 8 complex symbols with visible footprint supervision, then shape-only multiview rendering.'
    echo 'Default 8000 bootstrap and 500 render updates with frozen private128 semantics.'
    ;;
  *" --q1-content-gate "*)
    echo 'Train only q1 with a transmitter content gate, at 8 complex symbols per Gaussian.'
    echo 'Fresh channel weights and frozen private128 semantics. Default 8000 bootstrap + 500 render updates.'
    ;;
  *" --three-tier-joint "*)
    echo 'Joint 8/24/48 cumulative complex symbols per Gaussian. Fresh channel weights and frozen private128 semantics.'
    echo 'Three equal-weight losses per update. Default 8000 bootstrap + 250 render updates; all three tiers supervised each time.'
    echo 'Bootstrap validation at 500, 2000, 4000 and 8000. Default neighbor steps 0.'
    ;;
  *" --three-tier-scratch "*)
    echo '8/24/48 cumulative complex symbols per Gaussian. Fresh channel weights and frozen private128 semantic model.'
    echo 'Default per layer is 8000 bootstrap updates across both training scenes.'
    echo 'Bootstrap validation at 500, 2000, 4000 and 8000. Default neighbor steps 0.'
    ;;
  *)
    echo 'Eight cumulative budgets 8/16/24/32/40/48/56/64 complex symbols per Gaussian.'
    echo 'Default per layer is 500 bootstrap + 250 render updates, then 200 shared neighbor-only updates. Total 6200.'
    ;;
esac
if [[ " $* " != *" --three-tier-joint "* && " $* " != *" --q1-content-gate "* ]]; then
  echo 'Train the current channel layer only. Earlier layers stay frozen.'
fi
if [[ " $* " == *" --grouped-attribute-supervision "* ]]; then
  if [[ " $* " == *" --equal-attribute-weights "* ]]; then
    echo 'All tiers and both phases: shape=0.25, opacity=0.25, base RGB=0.25, high-order RGB=0.25.'
  else
    echo 'Both phases use the same tier-weighted shape, opacity, base RGB and high-order SH RGB losses.'
  fi
  if [[ " $* " == *" --grouped-latent-supervision "* ]]; then
    echo 'Both phases combine latent MSE and grouped attribute loss. Default coefficients: 1 and 0.01.'
  else
    echo 'Latent MSE is reporting only in both phases.'
  fi
  echo 'Render fine-tuning adds multiview rendering loss.'
fi
echo '32 rotating training views; inherit original validation/test cameras and heldout scenes.'
echo 'Final delivery verifies LDPC4096/6144 + 16QAM side files; all failures remain charged.'
echo 'Download OUT/review.tar.gz. Resume: same arguments, RESUME=1 and same OUT.'
exec "${PYTHON_BIN:-python}" -u -m gaussian_jscc.progressive_attribute_experiment \
  --semantic-checkpoint "$SEMANTIC" --out "$OUT" \
  --digital-python "${DIGITAL_PYTHON:-$HOME/miniforge3/envs/gs_digital/bin/python}" \
  "${INIT[@]}" "$@"
