#!/usr/bin/env bash
set -euo pipefail
usage() { echo 'Usage: bash scripts/author_v2_stage1/stage1.sh {preflight|smoke|compare|train|resume|evaluate}'; }
action=${1:-}
case "$action" in -h|--help) usage; exit 0;; preflight|smoke|compare|train|resume|evaluate) ;; *) usage >&2; exit 2;; esac
[[ $# == 1 ]] || { usage >&2; exit 2; }
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
python=${PYTHON:-python}
water=${UVTD_RAW:-/data/czy/datasets/UVTD_import/UVTD/Raw}
air=${FLICKR2K_HR:-/data/czy/datasets/Flickr2K}
vgg=${VGG:-/data/czy/weights/vgg19-dcbb9e9d.pth}
old=${OLD_G:-/data/czy/experiments/HSRUIE/stage1/stage1-full-20261110T141401/epoch_0100.pth}
released=${RELEASED_G:-$PWD/checkpoints/maps_cyclegan/latest_net_SAD.pth}
out=$(realpath -m -- "${OUT_ROOT:-/data/czy/experiments/HSRUIE/author-v2/stage1}")
run=${RUN_ID:-$action-$(date -u +%Y%m%dT%H%M%SZ)-$$}
inv_id=${INVENTORY_ID:-manifest-v1}
for name in "$run" "$inv_id"; do
  [[ $name =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || { echo 'Invalid run/inventory name' >&2; exit 2; }
done
for protected in "$water" "$air" "$(dirname "$old")" /data/czy/experiments/HSRUIE/stage1; do
  base=$(realpath -m -- "$protected")
  [[ "$out" != "$base" && "$out" != "$base/"* ]] || { echo "Protected output path: $out" >&2; exit 2; }
done
[[ ! -e "$out/$run" ]] || { echo "Run exists: $out/$run" >&2; exit 2; }
inv="$out/inventories/$inv_id"
mkdir -p -- "$out"
[[ -w "$out" ]] || { echo "Output is not writable: $out" >&2; exit 1; }
for file in "$vgg" "$old" "$released"; do
  [[ -r "$file" ]] || { echo "Missing weight: $file. Set VGG, OLD_G or RELEASED_G to a verified local file." >&2; exit 1; }
done
for dir in "$water" "$air"; do
  [[ -d "$dir" ]] || { echo "Missing image leaf: $dir. Set UVTD_RAW and FLICKR2K_HR." >&2; exit 1; }
done
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
if [[ $action == preflight ]]; then
  df -h -- "$out"
  "$python" -c 'import sys, torch, torchvision, cv2; from models.networks import define_G; from models.vggloss import Vgg19_out; from stage1_delivery import load_sad; print(sys.executable, sys.version, torch.__version__, torchvision.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"); print("visible CUDA devices:", torch.cuda.device_count())'
else
  [[ -f "$inv/ready.sha256" ]] || { echo 'Run preflight first with the same inventory ID.' >&2; exit 1; }
fi
"$python" -B stage1_delivery.py prepare --water-root "$water" --air-root "$air" --vgg "$vgg" \
  --old-g "$old" --released-g "$released" --inventory-dir "$inv" --probes "${PROBES:-12}" --seed "${SPLIT_SEED:-20261203}"
if [[ $action != preflight ]]; then (cd "$inv" && sha256sum -c ready.sha256); fi
data=(--underwater-root "$water" --inair-root "$air" --output-root "$out" --run-id "$run")
train=(--vgg-weights "$vgg" --g-init author-factory --ranking-protocol author-backup --device cuda:0
       --batch-size 2 --lr 0.0001 --beta1 0.5 --num-workers 0 --fixed-epochs 50 --decay-epochs 50
       --seed "${TRAIN_SEED:-20261203}" --inventory "$inv/inventory.json")
case "$action" in
  preflight)
    "$python" -B train_stage1.py --mode data-check "${data[@]}"
    (cd "$inv" && sha256sum inventory.json) > "$out/$run/inventory.sha256"
    if [[ ! -e "$inv/ready.sha256" ]]; then ln "$out/$run/inventory.sha256" "$inv/ready.sha256"; fi
    cmp "$out/$run/inventory.sha256" "$inv/ready.sha256";;
  smoke)
    exec "$python" -B train_stage1.py --mode smoke "${data[@]}" "${train[@]}" \
      --underwater-manifest "$inv/water-probe.txt" --inair-manifest "$inv/air-probe.txt";;
  compare)
    exec "$python" -B compare_stage1.py --water-root "$water" --air-root "$air" \
      --air-source Flickr2K-HR --air-manifest "$inv/air-diagnostic.txt" --water-manifest "$inv/water-diagnostic.txt" \
      --probe-air "$inv/air-probe.txt" --probe-water "$inv/water-probe.txt" --steps 100 --seed "${TRAIN_SEED:-20261203}" \
      --vgg "$vgg" --old-g "$old" --released-g "$released" --output "$out/$run";;
  train|resume)
    extra=()
    if [[ $action == resume ]]; then
      : "${CHECKPOINT:?Set CHECKPOINT to a completed formal epoch file}"
      ck=$(realpath -- "$CHECKPOINT")
      [[ ${ck##*/} =~ ^epoch_[0-9]+\.pth$ ]] || { echo 'Expected a formal epoch checkpoint' >&2; exit 2; }
      (cd "$(dirname "$ck")" && sha256sum -c -- "${ck##*/}.sha256")
      extra+=(--resume "$ck")
    fi
    if [[ -n ${STOP_AFTER_EPOCH:-} ]]; then extra+=(--stop-after-epoch "$STOP_AFTER_EPOCH"); fi
    exec "$python" -B train_stage1.py --mode train "${data[@]}" "${train[@]}" --save-early \
      --underwater-manifest "$inv/water-all.txt" --inair-manifest "$inv/air-all.txt" "${extra[@]}";;
  evaluate)
    : "${CHECKPOINT:?Set CHECKPOINT to a trusted local SAD or Stage 1 checkpoint}"
    exec "$python" -B stage1_delivery.py evaluate --water-root "$water" --air-root "$air" \
      --probe-air "$inv/air-probe.txt" --probe-water "$inv/water-probe.txt" --checkpoint "$CHECKPOINT" \
      --vgg "$vgg" --device "${EVAL_DEVICE:-cuda:0}" --output "$out/$run";;
esac
