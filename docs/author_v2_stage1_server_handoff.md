# Stage 1 · author-v2 服务器交接

2026-12-03，P1.3。本次交付到本地分支 `repro/author-v2`。建议顺序为环境与数据预检 → 单批 GPU Smoke → 真实 Flickr2K 四组各 100 步 → 审阅固定图像 → 决定是否启动 D 组正式训练。下文 Git 提交、推送、服务器及回传命令均由用户执行。

## 交付证据

| 本地检查 | 实际结果 |
|---|---|
| Stage 1 回归 | 在 hsruie 环境执行 `python -B -m unittest discover -s tests -p 'test_stage1*.py'`，53 项通过。新增 4 项覆盖互斥清单、数据/清单/权重篡改、裸权重和训练包严格加载、早期快照拒绝恢复、完整轮末恢复。训练入口测试用小模型与临时数据。 |
| 独立评价 | 本地 RTX 4060 Laptop、真实 VGG 与发布 SAD，在两对已有固定探针上做前向。`runs/p13-evaluator-verification-02` 完成 2 对、失败/跳过均为 0。两张 PNG 与十行指标的 `scores.json` 均和上轮相同权重的结果逐字节相等。此次空气图为历史诊断照片。 |
| Linux 命令接口 | 本地 Git Bash 的 `bash -n` 与脚本 help 通过，LF、无 BOM，Git 属性指定 `eol=lf`。用临时路径和记录参数的替身走完六个子命令，将捕获的 12 次 Python 命令逐一交给真实 argparse，验证 100 步、50+50、D 协议及 resume 参数。通过了四个 Python CLI help。未在实验室 Linux、3090 或真实 Flickr2K 上运行；也未重做四组训练。 |
| 工作区 | 已核实本地 `personal` 指向个人 fork，`origin` 指向作者仓库。原 Stage 1 技术基线与 50 步结果见上轮报告。本次未执行 Git 提交、远程操作或正式训练。 |

**源码事实**　`train_stage1.py` 增加诊断快照、非有限值检查、轮末 SHA-256、暂停与库存指纹；`stage1.py` 的加载器增加诊断包识别。训练图、SAD/VGG、排序、裁剪和归一化沿用已验收实现。`compare_stage1.py` 支持显式水下训练清单并检查与探针互斥。新 `stage1_delivery.py` 提供清单核验及独立评价；Shell 入口汇集为一个脚本的六个子命令。新增测试见 `tests/test_stage1_handoff.py`。[正式入口](../train_stage1.py#L179) · [加载合同](../stage1.py#L152) · [四组对照](../compare_stage1.py#L81) · [清单与评价](../stage1_delivery.py#L32) · [Bash 入口](../scripts/author_v2_stage1/stage1.sh)

**论文事实与工程选择**　印刷 pp.45–46 式(1)–(6)、p.47 IV.A 给出阶段目标、数据、裁剪及日程。D 组合了作者备份的排序和工厂初始化，优先作为正式候选；作者最终 init 参数、batch 语义仍未知。上轮只在少量替代空气图上观察到 B 的最低误差。服务器复核重点为空气重建、颜色细节、真实水下和可控失真响应。旧 G 的异常幅度没有单一最优方向。[上轮实施报告](author_v2_stage1_implementation.md)

## 1. 本地提交与服务器同步

**Windows PowerShell**，审阅清单后执行。以下列表含尚未提交的上轮交付文件和本轮修改。只提交列出的源码、脚本、测试及文档。历史报告引用的本地 runs 不随 Git 传输。

```powershell
Set-Location D:/Research/HSRUIE-author-v2
git branch --show-current
git remote get-url personal
git status -sb
git diff --check
git add -- .gitattributes stage1.py train_stage1.py compare_stage1.py stage1_delivery.py scripts/author_v2_stage1/stage1.sh tests/test_stage1_author.py tests/test_stage1_handoff.py docs/author_v2_design.md docs/author_v2_stage1_implementation.md docs/author_v2_stage1_server_handoff.md
git diff --cached --check
git diff --cached --name-only
git commit -m "Deliver author-v2 Stage 1 training, probes and Linux run scripts"
git push -u personal repro/author-v2
git rev-parse HEAD
```

**服务器 Bash**。首次同步使用独立 clone；先看到本地 push 成功。已存在同名目录时检查其分支和工作区，跳过 clone。

```bash
mkdir -p /home/czy/projects
cd /home/czy/projects
git clone --branch repro/author-v2 --single-branch https://github.com/ryllis1126/HSRUIE-reproduction.git HSRUIE-author-v2
cd HSRUIE-author-v2
git branch --show-current
git remote get-url origin
git rev-parse HEAD
```

后续更新在该 clone 内进行。比较提交号，保留现场改动；勿在现行实验中途更新代码。

```bash
cd /home/czy/projects/HSRUIE-author-v2
git status -sb
git pull --ff-only origin repro/author-v2
git rev-parse HEAD
bash -n scripts/author_v2_stage1/stage1.sh
```

## 2. 现场确认解释器、GPU、数据和权重

以下用历史服务器路径作为起点。已验证的本地栈为 Python 3.8.20、torch 2.0.1+cu118、torchvision 0.15.2+cu118、NumPy 1.24.4、Pillow 9.4.0、OpenCV 4.10.0。仓库旧 `environment.yml` 指定 torch 1.8.0 / torchvision 0.9.0，与交付入口所用的 `weights_only` 等接口不匹配。优先激活实验室已有 `hsruie` 环境。

```bash
cd /home/czy/projects/HSRUIE-author-v2
source /opt/anaconda3/etc/profile.d/conda.sh
conda activate hsruie
command -v python
python -c 'import sys,torch,torchvision,numpy,PIL,cv2; print(sys.executable, sys.version, torch.__version__, torchvision.__version__, numpy.__version__, PIL.__version__, cv2.__version__, torch.version.cuda)'
command -v tmux
nvidia-smi
df -h /data/czy "$PWD"
find /data/czy/datasets/Flickr2K -maxdepth 3 -type d
```

在获准使用的 GPU 上操作。输入实际 GPU 编号、含 2650 张原始 HR 图像的**叶目录**；如路径变动，修改下列对应变量。Raw 根应含 5380 张图。每个正式轮末会新增含 Adam 状态的 checkpoint，需为 100 份轮末包、早期快照、诊断和日志预留空间，可用首轮文件大小估算并持续查看。

```bash
export PROJECT="$PWD" PYTHON="$(command -v python)"
read -rp '获准使用的物理 GPU 编号: ' CUDA_VISIBLE_DEVICES
read -erp 'Flickr2K HR 图像叶目录: ' FLICKR2K_HR
export CUDA_VISIBLE_DEVICES FLICKR2K_HR
export UVTD_RAW=/data/czy/datasets/UVTD_import/UVTD/Raw
export VGG=/data/czy/weights/vgg19-dcbb9e9d.pth
export OLD_G=/data/czy/experiments/HSRUIE/stage1/stage1-full-20261110T141401/epoch_0100.pth
export RELEASED_G="$PROJECT/checkpoints/maps_cyclegan/latest_net_SAD.pth"
export OUT_ROOT=/data/czy/experiments/HSRUIE/author-v2/stage1
export PROBES=12 SPLIT_SEED=20261203 TRAIN_SEED=20261203 INVENTORY_ID=manifest-v1
ls -ld -- "$UVTD_RAW" "$FLICKR2K_HR"
ls -lh -- "$VGG" "$OLD_G" "$RELEASED_G"
sha256sum -- "$VGG" "$OLD_G" "$RELEASED_G"
"$PYTHON" -c 'import torch; assert torch.cuda.device_count()==1; print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())'
```

| 资产 | 必须匹配的 SHA-256 |
|---|---|
| VGG19 预训练权重 | `dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44` |
| 原 v1 正式 G · Epoch 100 包 | `5fc14710bd841e9055973af9b6219a6027beb0a6c7a218399e9991b0d8a8e215` |
| 作者发布的裸 SAD · 来源阶段未知 | `0d66726fbf23257dead2328bd41afa90fcc145cdc5a41b9d4585a80315c1b63b` |

默认发布 SAD 已在本地 Git 树中核实为跟踪文件，服务器 clone 后仍须校验。找不到权重或数据时，先定位已有资产，再将 `VGG`、`OLD_G`、`RELEASED_G`、`UVTD_RAW` 或 `FLICKR2K_HR` 改指实际位置。若服务器确实缺失，从可信旧项目、批准的数据归档或已核验的备份恢复后重新执行校验。以下为只读查找命令。

```bash
find /data/czy /home/czy/projects -type f \( -name vgg19-dcbb9e9d.pth -o -name latest_net_SAD.pth -o -name epoch_0100.pth \) -print
find /data/czy/datasets -type d \( -iname '*flickr*' -o -iname '*HR*' -o -name Raw \) -print
```

如需补齐 VGG 和旧 G，可以在服务器先用 `incoming=$(mktemp -d /data/czy/hsruie-weights-XXXXXX); printf '%s\n' "$incoming"` 创建空目录。在本地 PowerShell 使用已核验的文件上传，然后回到同一服务器 shell 设置 `export VGG="$incoming/vgg19-dcbb9e9d.pth" OLD_G="$incoming/stage1_epoch_0100.pth"`。发布 SAD 由独立 clone 中的跟踪文件提供。数据缺失时从实验室批准的数据源准备原始 Raw 与 Flickr2K HR 叶目录，重新核对数量和逐文件清单。

```powershell
$server = Read-Host '已核实的 SSH 别名'
$incoming = Read-Host '服务器刚创建的空目录绝对路径'
scp D:/Research/HSRUIE/model_data/vgg19-dcbb9e9d.pth D:/Research/HSRUIE/model_data/formal_eval/stage1_epoch_0100.pth "${server}:$incoming/"
```

**保存本次命令上下文**。同一实验批次复用下面的 `TAG`、路径和种子。环境文件仅包含本段显式列出的变量。重连后用 `source` 载入该文件，然后 `cd "$PROJECT"`。

```bash
mkdir -p "$OUT_ROOT/logs" "$HOME/.config/hsruie-author-v2"
export TAG="$(date -u +%Y%m%dT%H%M%SZ)-$$"
export STATE="$HOME/.config/hsruie-author-v2/$TAG.env"
( set -C
  for key in PROJECT PYTHON CUDA_VISIBLE_DEVICES FLICKR2K_HR UVTD_RAW VGG OLD_G RELEASED_G OUT_ROOT PROBES SPLIT_SEED TRAIN_SEED INVENTORY_ID TAG STATE; do
    printf 'export %s=%q\n' "$key" "${!key}"
  done > "$STATE"
)
printf '下次会话载入: source %q\n' "$STATE"
```

## 3. Preflight、真实 Smoke 和 100 步短程实验

逐段执行，每一步检查成功退出及输出后再进行下一步。入口为 `bash scripts/author_v2_stage1/stage1.sh ACTION`，不依赖可执行位。脚本切到自身所在项目根。在 `CUDA_VISIBLE_DEVICES` 选定设备后，进程内使用 `cuda:0`。

```bash
cd "$PROJECT"
RUN_ID="preflight-$TAG" bash scripts/author_v2_stage1/stage1.sh preflight
cat "$OUT_ROOT/preflight-$TAG/end.json"
wc -l "$OUT_ROOT/inventories/$INVENTORY_ID/"*.txt
```

**源码事实**　preflight 检查环境、空间、输出可写、原始文件数及三份权重的摘要，给每张原图计算 SHA-256，生成两域各三份清单，再走正式 data-check 解码与尺寸检查。`all` 用于正式全域训练，`probe` 为固定探针，`diagnostic` 是剔除探针后的短程池。默认每域 12 张探针（支持相同数量的更多探针）；每域至少保留一张训练图，100 步对照还需至少 200 张非探针水下图。data-check 通过才写 ready 摘要。后续动作逐文件重新验证，发现数据、权重或清单变化会报错；大数据集的读取耗时属于预检。变更探针数、分割种子或真实数据时另设 `INVENTORY_ID`，保留旧清单。[清单实现](../stage1_delivery.py#L32)

```bash
RUN_ID="smoke-$TAG" bash scripts/author_v2_stage1/stage1.sh smoke
cat "$OUT_ROOT/smoke-$TAG/end.json"
```

Smoke 采用真实 VGG、从工厂初始化的 SAD、每域 2 张、一次更新，验证权重恢复。随后执行 **A/B/C/D 各 100 步**。以下命令在前台运行，可置于用户单独开的 tmux 会话中。短程 checkpoint 只用作诊断。

```bash
RUN_ID="compare-$TAG" bash scripts/author_v2_stage1/stage1.sh compare
cat "$OUT_ROOT/compare-$TAG/end.json"
ls "$OUT_ROOT/compare-$TAG/"{A,B,C,D}/probe_100/
```

A/B 共用构造器初值，C/D 共用工厂初值；A/C 用旧排序，B/D 用作者排序。程序校验组内初始指纹及所有组逐批输入像素哈希。`plan.json` 留下图像、坐标与探针，`steps.jsonl` 记录每组实际输入。比较 `probe_000/010/050/100` 中的同图输出以及 `old_epoch100`、`released_SAD` 参照。CUDA bilinear backward 在已验证版本仅支持确定性警告模式。100 步结束后由用户判断是否另开正式 D 组。

## 4. 正式 D 组、整轮暂停与恢复

**实际参数**　`train_stage1.py --mode train`。脚本显式设置 `--g-init author-factory --ranking-protocol author-backup --fixed-epochs 50 --decay-epochs 50 --batch-size 2 --lr 0.0001 --beta1 0.5 --num-workers 0 --seed 20261203 --device cuda:0 --save-early`。Adam β2=.999；FP32。每域两张，未丢弃尾批，RGB [-1,1]、随机 crop256、水下 D-11 反射规则。先构造冻结 VGG，再由公开工厂在目标设备以默认 normal(0,0.02) 初始化 SAD。正式采用整套 UVTD/Flickr2K 清单，如此可沿用旧数据协议；固定探针均在正式训练清单内，只能用于功能监测。按预检数量计算每轮 2690 个更新。仅 E/G 生效，无 LOW、CLIP 或下游网络。

**原生 CLI 默认值**　`--mode`、双域 root、output-root、run-id 必填，模型模式另需 VGG 与显式 g-init；smoke/train 要求两份 manifest。原生 ranking 默认为 legacy，device 为 cpu，seed 为 20261109；其余 batch、lr、beta1、workers、50+50 与上段相同。原生 save-early 关闭，stop-after-epoch、inventory、resume 均可省略。compare 原生默认 50 步、seed 20261203，脚本固定 100 步。evaluate 原生默认 CPU，Shell 默认 cuda:0，可用 `EVAL_DEVICE=cpu` 覆盖。每个动作可覆盖 `RUN_ID`；输出目录已存在即拒绝写入。路径、解释器、探针数、两种种子均通过上节环境变量覆盖。[参数定义](../train_stage1.py#L25) · [四组入口](../compare_stage1.py) · [评价参数](../stage1_delivery.py#L131)

**仅在决定启动后**执行下列函数定义与第一次调用。tmux 子进程显式载入本次环境；日志用独占创建，运行目录独立于 v1。先在**第 1 轮末**人工检查，全程保持 100 轮学习率日程。

```bash
launch_stage1() {
  local action="$1" segment="$2" until_epoch="$3" ck="$4"
  tmux new-session -d -s "$segment" -c "$PROJECT" bash -c '
    set -euo pipefail
    source "$1"
    export RUN_ID="$2"
    unset STOP_AFTER_EPOCH CHECKPOINT
    if [[ -n $4 ]]; then export STOP_AFTER_EPOCH="$4"; fi
    if [[ -n $5 ]]; then export CHECKPOINT="$5"; fi
    cd "$PROJECT"
    set -C
    exec > "$OUT_ROOT/logs/$RUN_ID.log" 2>&1
    exec bash scripts/author_v2_stage1/stage1.sh "$3"
  ' _ "$STATE" "$segment" "$action" "$until_epoch" "$ck"
}
launch_stage1 train "D-e1-$TAG" 1 ''
```

```bash
tmux ls
tail -n 30 "$OUT_ROOT/logs/D-e1-$TAG.log"
cat "$OUT_ROOT/D-e1-$TAG/end.json"
```

训练中可用 `tail -f` 跟踪日志，Ctrl-C 只退出 tail。等轮末 end.json 出现后再评价。计划外需安全停止时，在**当前训练 segment 目录已经创建后**操作，例如第一段用 `touch "$OUT_ROOT/D-e1-$TAG/STOP_AFTER_EPOCH"`。训练在下一个完整轮末保存 G、Adam、scheduler、RNG、已完成 epoch/step 及配置，发布校验文件后退出。进程或节点意外中断时，以最后一个存在且通过 `.pth.sha256` 校验的完整轮末包为准。若首轮尚未写完，需要重新从头启动新 run。不要用 SIGKILL 作为常规暂停手段。

**固定探针评价**。同一清单、中心裁剪和 D-11。下列三次评价使用互不相同的结果目录。换 `CHECKPOINT` 可评价受信任的裸 SAD、正式包、早期诊断包、旧 G 或发布 SAD。早期 `step_000000/000001/000010/000050/000100/000250/001000.pth` 在对应步实际到达时保存。它们仅含诊断权重及配置，不含可精确恢复的 epoch 内采样状态。

```bash
CHECKPOINT="$OUT_ROOT/D-e1-$TAG/epoch_0001.pth" RUN_ID="eval-e1-$TAG" bash scripts/author_v2_stage1/stage1.sh evaluate
CHECKPOINT="$OLD_G" RUN_ID="eval-old-$TAG" bash scripts/author_v2_stage1/stage1.sh evaluate
CHECKPOINT="$RELEASED_G" RUN_ID="eval-released-$TAG" bash scripts/author_v2_stage1/stage1.sh evaluate
ls "$OUT_ROOT/eval-e1-$TAG/probes/"
```

每个 `pair_N.png` 左输入/参考、右输出，从上到下依次为空气原图、同一空气裁剪 0.35/0.70 强度的合成光幕、水下裁剪、三尺度特征同时按 50% 混合后的解码。插值行左侧为像素混合参照。`scores.json` 给出各行 L1、余弦、输出亮度 P95−P05；`run.json` 含源权重 SHA、各图摘要、裁剪坐标、训练清单同名项及脚本摘要。缺少来源清单时标为 unknown。短程探针只相对于当次短程训练排除；v1 的 UVTD 域及本次正式全域均有重叠，发布 SAD 历史未知。人工光幕只用于响应诊断，SUIM TEST 全程不参与。[探针计算](../compare_stage1.py#L52) · [独立评价](../stage1_delivery.py#L84)

**审阅后逐段继续**。同一逻辑训练保留原 schedule、配置、清单、设备和种子，以新 run ID 保存下一段；从 `epoch+1` 开始。轮 1 → 5 和轮 5 → 100 分别在决定继续后执行，两个调用不要连续粘贴。重连后重新载入 `STATE` 并定义上面的函数。

```bash
launch_stage1 resume "D-e5-$TAG" 5 "$OUT_ROOT/D-e1-$TAG/epoch_0001.pth"
```

第 5 轮暂停后：

```bash
cat "$OUT_ROOT/D-e5-$TAG/end.json"
CHECKPOINT="$OUT_ROOT/D-e5-$TAG/epoch_0005.pth" RUN_ID="eval-e5-$TAG" bash scripts/author_v2_stage1/stage1.sh evaluate
```

批准继续余下 95 轮后：

```bash
launch_stage1 resume "D-final-$TAG" '' "$OUT_ROOT/D-e5-$TAG/epoch_0005.pth"
```

## 5. 最小结果回传

以下示例在 epoch 1 审阅点打包。只选摘要、一次运行的配置/来源、探针指标和少量同图 PNG；训练权重及完整数据留在服务器。新阶段可替换实际完成的 run 名。若要逐图复核，再增加相应 PNG。归档在独占目录写入。

```bash
return_dir=$(mktemp -d "$OUT_ROOT/return-$TAG-XXXXXX")
archive="$return_dir/stage1-p13-$TAG.tar.gz"
tar -czf "$archive" -C "$OUT_ROOT" \
  "preflight-$TAG/end.json" "smoke-$TAG/end.json" \
  "compare-$TAG/end.json" \
  "compare-$TAG/"{A,B,C,D}"/probe_100/"{scores.json,pair_0.png} \
  "D-e1-$TAG/run.json" "D-e1-$TAG/effective_config.json" "D-e1-$TAG/end.json" \
  "D-e1-$TAG/epoch_0001.pth.sha256" "eval-e1-$TAG/run.json" "eval-e1-$TAG/end.json" \
  "eval-e1-$TAG/probes/"{scores.json,pair_0.png,pair_1.png}
sha256sum "$archive"
printf '用于 scp 的服务器绝对路径: %s\n' "$archive"
```

Windows PowerShell 中核实实验室 SSH 别名后执行，输入上一步实际路径，保存到新的时间戳目录。比对本地 SHA-256 与服务器输出。

```powershell
$serverAlias = Read-Host '输入已核实的 SSH 别名（历史值 lab-server1-czy）'
$remoteArchive = Read-Host '粘贴服务器打印的归档绝对路径'
$destination = Join-Path (Get-Location) ('runs/returned-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $destination -ErrorAction Stop | Out-Null
scp "${serverAlias}:$remoteArchive" "$destination/"
if ($LASTEXITCODE -ne 0) { throw 'scp failed' }
Get-ChildItem -LiteralPath $destination -File | Get-FileHash -Algorithm SHA256
```
