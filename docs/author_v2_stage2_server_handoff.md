# Stage 2 author-v2 服务器交接

2026-12-06，P2.3 部署准备。使用 `repro/author-v2` 的新入口。正式 D E100 是首试 G，sha256 为 `8bcde3a973389f4839be3e24fcb5383a1fd96cde4d67cc4848663d7138668748`。现场依次执行预检、单批 smoke、50 步短程并审阅图像，再决定正式训练。下方命令由现场操作者在对应阶段执行。正式训练、正式恢复及独立评价的参数接口已在本地核对，现场真实 E100 与 3090 的结果待验收。

## 1. 路径和参数

在项目目录激活本机已有 hsruie 环境。RN50 路径填写现场已核实的文件，CLI 只读本地权重。选择单块已分配 GPU。下方用 Stage 1 已有固定水下探针/分割清单，`water-diagnostic.txt` 排除了 `water-probe.txt`。两个用途的清单仍需在现场预检中核对。正式使用 `water-all.txt`，与固定探针重叠属于预期。

```bash
cd /home/czy/projects/HSRUIE-author-v2
conda activate hsruie
PYTHON="$(command -v python)"
git branch --show-current
git rev-parse HEAD
git status --short
nvidia-smi
read -rp '已分配物理 GPU 编号: ' CUDA_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1
RAW=/data/czy/datasets/UVTD_import/UVTD/Raw
VGG=/data/czy/weights/vgg19-dcbb9e9d.pth
read -erp '本地 RN50.pt 完整路径: ' CLIP_RN50
G=/data/czy/experiments/HSRUIE/author-v2/stage1/D-final-20261203T074110Z-2475447/epoch_0100.pth
G_SHA=8bcde3a973389f4839be3e24fcb5383a1fd96cde4d67cc4848663d7138668748
LISTS=/data/czy/experiments/HSRUIE/author-v2/stage1/inventories/manifest-v1
OUT=/data/czy/experiments/HSRUIE/author-v2/stage2
TAG="$(date -u +%Y%m%dT%H%M%SZ)-$$"
SEED=20261206
common=(--protocol paper --underwater-root "$RAW" --output-root "$OUT"
        --vgg-weights "$VGG" --clip-weights "$CLIP_RN50"
        --stage1-checkpoint "$G" --g-sha256 "$G_SHA"
        --device cuda:0 --seed "$SEED" --batch-size 2 --num-workers 0
        --fixed-epochs 100 --decay-epochs 100 --lr 0.0001)
s2() { "$PYTHON" -B train_stage2_author_v2.py "${common[@]}" "$@"; }
"$PYTHON" -B train_stage2_author_v2.py --help
df -h /data/czy
```

同一次正式训练及恢复保留相同代码、路径、`common`、输入清单、预检库存和环境。VGG 预期 SHA-256 为 `dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44`，RN50 为 `afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762`。替换候选时使用其真实路径及 SHA-256，并创建新的 run。完整模型和 Adam 随每轮保存，按每包约 0.45 GB 估计 200 轮约 90 GB，建议用现场首轮实际文件大小核实容量。目录与 checkpoint 均采用独占新建。

## 2. 预检、Smoke、短程

```bash
s2 --mode preflight --run-id "preflight-$TAG" \
   --underwater-manifest "$LISTS/water-all.txt" \
   --probe-manifest "$LISTS/water-probe.txt"
INV="$OUT/preflight-$TAG/inventory.json"
cat "$OUT/preflight-$TAG/end.json"

s2 --mode smoke --run-id "smoke-$TAG" \
   --inventory "$INV" --underwater-manifest "$LISTS/water-diagnostic.txt" \
   --probe-manifest "$LISTS/water-probe.txt"
cat "$OUT/smoke-$TAG/end.json"

s2 --mode short --run-id "short-$TAG" --steps 50 \
   --inventory "$INV" --underwater-manifest "$LISTS/water-diagnostic.txt" \
   --probe-manifest "$LISTS/water-probe.txt"
cat "$OUT/short-$TAG/end.json"
```

预检确认 G 的实际格式及完整加载，逐文件完成解码、短边政策检查和 SHA-256。后续阶段验证相同根、相对路径、大小和 mtime_ns，复用库存的逐文件摘要，避免每次重读全量像素。数据迁移或变动应重新预检。大小/mtime 均被人为恢复时，需要重新预检才能检测字节变更。Smoke 检查首批实际更新、三个图像损失的梯度和固定模块指纹。短程审阅 Step0/1/10/50 的 `probes.json` 和 `comparison.png`，重点检查 Xc 是否丢失轮廓、有共同色偏或对比度骤减。

## 3. 正式与轮末恢复

确认 smoke、短程结果和阶段授权后，可用以下命令以完整 100+100 学习率日程启动并在 Epoch1 存档停下。每轮消耗 2690 步。提交给调度器或 tmux 的具体方式由现场环境决定。轮末暂停也可通过已启动 run 目录中的 `STOP_AFTER_EPOCH` 文件请求。

```bash
s2 --mode train --run-id "formal-$TAG" --stop-after-epoch 1 \
   --inventory "$INV" --underwater-manifest "$LISTS/water-all.txt" \
   --probe-manifest "$LISTS/water-probe.txt"
cat "$OUT/formal-$TAG/end.json"

CK="$OUT/formal-$TAG/epoch_0001.pth"
(cd "$(dirname "$CK")" && sha256sum -c -- "$(basename "$CK").sha256")
s2 --mode train --run-id "resume-$TAG" --resume "$CK" \
   --inventory "$INV" --underwater-manifest "$LISTS/water-all.txt" \
   --probe-manifest "$LISTS/water-probe.txt"
```

恢复前检查 epoch/step/scheduler、配置、实际代码、权重、环境和库存。新的 run 记录原检查点摘要。暂停点用绝对轮号，恢复段默认走到 200。轮内中断时以有 SHA-256 sidecar 的上一轮完整包为恢复点。短程诊断没有正式轮末包。

## 4. 独立轮末评价与回传

在正式 run 轮末选定 checkpoint 后，固定探针独立复跑。下例评价首轮完整包。输出记录固定探针与被评价训练包实际清单之间的字节摘要重叠。

```bash
s2 --mode evaluate --run-id "evaluate-e1-$TAG" --checkpoint "$CK" \
   --inventory "$INV" --underwater-manifest "$LISTS/water-all.txt" \
   --probe-manifest "$LISTS/water-probe.txt"
cat "$OUT/evaluate-e1-$TAG/end.json"

tar --exclude='*.pth' -C "$OUT" -czf "$OUT/stage2-review-$TAG.tar.gz" \
    "preflight-$TAG" "smoke-$TAG" "short-$TAG" "formal-$TAG" "evaluate-e1-$TAG"
sha256sum "$OUT/stage2-review-$TAG.tar.gz"
```

回传归档含运行与有效配置、预检、完整指标、探针和轮末摘要。需要进一步核验权重本体时单独登记并传输所选检查点。

## 5. 建议提交清单

- `stage2_author_v2.py`、`stage2_author_v2_diagnostics.py`、`train_stage2_author_v2.py`
- `tests/test_stage2_author_v2.py`、`tests/test_stage2_author_v2_diagnostics.py`、`tests/test_stage2_author_v2_cli.py`
- `docs/author_v2_stage2_design.md`、`docs/author_v2_stage2_implementation.md`、`docs/author_v2_stage2_server_handoff.md`

历史实验、数据、权重及作者私人附件分别留存。功能验证与本地证据见 [实施记录](author_v2_stage2_implementation.md)。
