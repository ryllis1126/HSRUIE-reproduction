#!/usr/bin/env bash
# Usage and the recorded server layout are documented in docs/p2.5/stage2_paired_from_scratch.md.
set -euo pipefail
cd "$(dirname "$0")/.."
action=${1:?expected train, resume, evaluate or pack}
profile=${2:?expected profile}
run=${3:?expected run ID}
shift 3
case "$profile" in R4-Ref|R5-Ref) ;; *) exit 2 ;; esac
[[ "$run" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
base=/data/czy/experiments/HSRUIE/author-v2
s2="$base/stage2"
root="$base/stage2-paired/$profile"
raw=/data/czy/datasets/UVTD_import/UVTD/Raw
ref=${REFERENCE_ROOT:-"$(dirname "$raw")/Reference"}
p50="$s2/probe50-p50-20261208T103513Z-3512922.txt"
args=(--profile "$profile" --underwater-root "$raw" --reference-root "$ref"
  --pair-sha256 50ae3835b26c01a574ac2c997db481221e34eb15fb9fd6aa6ecaa5a5cec9c044
  --underwater-manifest "$base/stage1/inventories/manifest-v1/water-all.txt" --probe-manifest "$p50"
  --inventory "$s2/preflight-20261206T101157Z-3065317/inventory.json"
  --source-config "$s2/resume-20261207T013103Z-3290304/effective_config.json"
  --vgg-weights /data/czy/weights/vgg19-dcbb9e9d.pth --clip-weights /home/czy/.cache/clip/RN50.pt
  --stage1-checkpoint "$base/stage1/D-final-20261203T074110Z-2475447/epoch_0100.pth" --device cuda:0)
checkpoint_args() {
  local dir=$1 epoch=$2 file digest
  [[ "$dir" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ && "$epoch" =~ ^(0|[1-9][0-9]*)$ ]]
  printf -v file 'epoch_%04d.pth' "$epoch"
  read -r digest stored < "$root/train/$dir/$file.sha256"
  [[ "$stored" == "$file" && "$digest" =~ ^[a-f0-9]{64}$ ]]
  ck=(--checkpoint "$root/train/$dir/$file" --checkpoint-sha256 "$digest" --expected-epoch "$epoch")
}
case "$action" in
  train)
    [[ $# = 0 ]]
    python -B train_stage2_paired.py train "${args[@]}" --run-id "$run" --output-root "$root/train" --end-epoch 20
    ;;
  resume)
    [[ $# = 3 ]]
    checkpoint_args "$1" "$2"
    python -B train_stage2_paired.py train "${args[@]}" "${ck[@]}" --run-id "$run" --output-root "$root/train" --end-epoch "$3"
    ;;
  evaluate)
    if [[ $# = 0 ]]; then set -- 0 1 5 10 15 20; fi
    for epoch in "$@"; do
      checkpoint_args "$run" "$epoch"
      python -B train_stage2_paired.py evaluate "${args[@]}" "${ck[@]}" --run-id "$run-E$epoch" --output-root "$root/eval"
    done
    ;;
  pack)
    # Pass any earlier segment IDs after the final run ID to collect interrupted runs.
    mkdir -p "$root/delivery"
    bundle="$root/delivery/$run-$(date -u +%Y%m%dT%H%M%SZ)-$$.tar.gz"
    test ! -e "$bundle"
    members=()
    shopt -s nullglob
    for segment in "$run" "$@"; do
      [[ "$segment" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]]
      members+=("train/$segment")
      for path in "$root/eval/$segment"-E*; do
        test -s "$path/end.json"
        members+=("eval/${path##*/}")
      done
    done
    python - "$root" "${members[@]}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
verified = set()
for member in sys.argv[2:]:
    if not member.startswith('eval/'):
        continue
    folder = root/member
    def read(name):
        return json.loads((folder/name).read_text(encoding='utf-8'))
    end, source = read('end.json'), read('checkpoint_source.json')
    epoch = source['epoch']
    if (end['status'],end['epoch'],end['global_step'],end['processed_images'],end['failed'],end['skipped']) != (
            'evaluation completed',epoch,epoch*2690,50,0,0):
        raise ValueError(f'Incomplete evaluation: {folder}')
    ck = Path(source['path'])
    if ck.with_suffix('.pth.sha256').read_text().split() != [source['sha256'],ck.name]:
        raise ValueError(f'Checkpoint identity mismatch: {folder}')
    if ([r['index'] for r in read('paired_metrics.json')['probes']] != list(range(50)) or
            any(len(list((folder/sub).glob(pattern))) != 50 for sub,pattern in
                [('probes','probe_*.png'),('reference','probe_*.png'),('reference','ref_*.png')])):
        raise ValueError(f'Missing probe products: {folder}')
    verified.add(epoch)
if not {0,1,5,10,15,20} <= verified:
    raise ValueError(f'Incomplete E0-E20 evaluation coverage: {sorted(verified)}')
PY
    tar --exclude='*.pth' -czf "$bundle" -C "$root" "${members[@]}" -C "$s2" "$(basename "$p50")"
    (cd "$root/delivery" && sha256sum "$(basename "$bundle")" > "$(basename "$bundle").sha256")
    printf '%s\n' "$bundle"
    ;;
  *) exit 2 ;;
esac
