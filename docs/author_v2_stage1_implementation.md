# HSR-UIE Stage 1 作者备份候选协议实施报告

2026-12-03 · 本地 Windows · 分支 `repro/author-v2` · 基于 `ed8bb1354f0c6473af726ab8c1a7c715b15dfaad`，本轮实现尚未提交。

**结论**　Stage 1 候选协议通过 49 项单元/入口测试和真实 VGG GPU Smoke。四组各完成 50 次更新。两张留出空气照片上，作者排序在两种初始化下均降低了重建误差；四组均仍有显著的红紫色偏和边缘伪色。建议先在 Flickr2K 上重复有留出样本的小规模对照。此次证据不足以选定正式训练协议或阶段权重。[第 50 步固定图对照](../runs/stage1-four-arm-50-02/probe-comparison.png)

## 旧工程与恢复材料

**实验事实**　旧目录 `D:/Research/HSRUIE` 仍位于 `repro/stage1`。新目录 `D:/Research/HSRUIE-author-v2` 是独立 worktree，二者共享 Git 对象和分支登记。私有快照 `D:/Research/HSRUIE-v1-private-20261203` 保存旧 HEAD、status、暂存/未暂存补丁（均为空）、20 个未跟踪文件及 827 个 ignored 文件，包括历史 runs、权重和诊断代码。复制时按 SHA-256 校验，实验后又逐项核对 847 个原文件及旧 Git status。作者两份 Python 附件与交接文档在快照中另行按字节保存。已另外创建并通过 git bundle verify 校验 tracked-repro-stage1.bundle，包含旧分支完整提交历史。外部数据集沿用原位置，只读使用。本地同盘快照可防止开发覆盖，无法抵御整盘故障。[资产清单](D:/Research/HSRUIE-v1-private-20261203/manifest.csv)

## 生效的实现与兼容性

| 证据 | 实施及影响 |
|---|---|
| 论文事实 · 印刷 pp.45–46 式(1)–(6)，p.47 IV.A | 固定预训练 VGG，水下与空气共享 G。空气 mean L1 权重 1，水下 0.1，排序 margin 与系数均为 1。Adam，仅更新 SAD。本轮每域 2 张 RGB 图，256 裁剪、归一化至 [-1,1]。D-11 小图反射填充沿用本地工程选择。 |
| 作者备份 · S1 原件 81–94、103–124、134–141 行 | 显式语义输入 Xa/Xu。作者候选按每图 CHW 计算 dot/(两范数乘积+1e-8)，再算 ReLU(1−(mean(s_air)−mean(s_water)))。原件 real_A/real_B 的数据集映射由权重与公式推断，历史启动参数未知。旧分支使用逐图 cosine_similarity 和逐对 hinge 后平均。[排序及损失](../stage1.py#L24) |
| 工程选择 · 初始化 | 新 `--g-init author-factory` 调公开 define_G('SAD')；CUDA 上先移设备并包装，再以工厂默认 normal(0,0.02)、卷积 bias=0 初始化。取出内部 SAD，严格保存原键名。作者实际 init_type/gain 待确认。constructor 和旧 CPU author-normal 都保留；未指定 `--ranking-protocol` 时沿用 legacy。[构造](../stage1.py#L77) · [入口](../train_stage1.py#L24) |
| 工程选择 · 数值边界 | 备份手写 sqrt(sum(x²)) 在精确零向量处可产生 NaN 梯度，新版使用 vector_norm 在该点的零次梯度，保持分母 +1e-8 的位置及前向目标。ReLU 在 hinge 恰为零时给零梯度。不同范数归约核的浮点舍入允许微小差异。[实现](../stage1.py#L32) · [回归测试](../tests/test_stage1_author.py) |
| 工程选择 · 恢复 | checkpoint 保存未包装的 G、Adam、调度器、RNG 及配置。旧包缺 ranking 字段时解释为 legacy。错协议拒绝恢复，同协议恢复后的下一步参数一致。短程诊断 checkpoint 带专用配置和 step，供分析使用。正式入口仍以整轮恢复。[恢复](../stage1.py#L152) |
| 实际 Forward | E→共享 SAD，空气和水下各一次。人工失真、三尺度特征插值仅用于固定探针。NC、失真分支、LOW、HIGH2、HIGH3、CLIP、任务模型均未加载，LOW 未执行。[训练步](../stage1.py#L181) · [探针](../compare_stage1.py#L52) |

## 单元测试与真实权重 Smoke

**实验事实**　旧工作区的测试通配符命中 58 项，含 15 项未跟踪的 Stage 1/2 联合评价测试。独立 worktree 的 Stage 1 基线有 43 项。本轮新增 6 项，最终在新目录运行下列命令，49 项全部通过。覆盖手算备份数值及两域梯度、混合 batch、正负及边界 hinge、极小/精确零范数、工厂权重逐键相等，以及旧配置和作者协议恢复后的下一次更新。

```powershell
Set-Location D:/Research/HSRUIE-author-v2
& D:/Miniconda3/envs/hsruie/python.exe -B -m unittest discover -s tests -p 'test_stage1*.py' -v
```

**实验事实**　`author-v2-stage1-smoke-01` 于北京时间 14:43:20–14:43:24 完成一次真实更新。RTX 4060 Laptop，torch 2.0.1+cu118，torchvision 0.15.2+cu118，cuDNN 8700。真实预训练 VGG19；SAD 从工厂初始化。每域 2 张，实际输入为 astronaut、coffee 与 UVTD 39、406。两个生成输出收到有限非零梯度，E 保持冻结且状态未变；122 个 G 参数张量更新，只有历史已知的两组闲置下采样卷积共 4 个参数张量无梯度。保存并严格恢复后输出相符。[配置与初始哈希](../runs/author-v2-stage1-smoke-01/effective_config.json) · [结束记录与 checkpoint 哈希](../runs/author-v2-stage1-smoke-01/end.json)

## 四组短程对照

**实验事实**　`stage1-four-arm-50-02`，北京时间 14:46:01–14:47:05。每组 50 步，每步每域 2 张；共 200 次更新，每域处理 400 张次，无失败或跳过。已检查的数据位置未找到 Flickr2K，因此空气训练池采用 scikit-image 的三张实拍照片 coffee、motorcycle_left、rocket。留出的 astronaut、chelsea 只参与本次四组的固定评价。水下训练使用 100 张互异 UVTD Raw，排除探针 39、406。这里的“留出”仅相对本轮四组；旧权重曾使用整个 UVTD Raw 域。SUIM TEST 未参与。[完整命令、版本和源码](../runs/stage1-four-arm-50-02/run.json) · [数据哈希、顺序、坐标及探针](../runs/stage1-four-arm-50-02/plan.json)

种子 20261203，FP32，Adam lr=1e-4、betas=(0.5,0.999)，短程保持学习率。固定训练像素和探针；50 批双域输入字节摘要逐组相等。A/B 的初始 SAD 指纹为 `7a2a84edf5c83ac69108d71e4529d117a8a47f83a2e640a9fb23b90eb003bc6b`，C/D 为 `dc89b05f6f5a5eb3646cfdcfc620dce54ec8924afa42a601e9639550e7465815`。两组初始化各自重播同一随机种子。每组 step 0、1、10、50 独占保存 checkpoint 和 SHA-256，已复核 16 个文件；step 0、10、50 另存逐图 PNG 和指标。

**确定性边界**　首次运行 `stage1-four-arm-50-01` 启用严格确定性，在 A 组第一次反向遇到 PyTorch 2.0.1 的 CUDA bilinear upsample backward 不支持确定性实现，已完成更新数为零。保留失败目录。第二次保持同一模型，启用确定性警告模式、cuDNN deterministic、关闭 benchmark 和 TF32，设置 CUBLAS_WORKSPACE_CONFIG=:4096:8。GPU 更新仍可能有微小非确定性。[首次失败记录](../runs/stage1-four-arm-50-01/failure.json)

**固定探针结果**　下表为空气和水下各两张图的均值。空气 L1 在 [-1,1] 域计算。失真列对同一空气裁剪添加固定强度 0.70 的蓝绿色光幕后，计算该输入与 G(E(输入)) 的余弦相似度。水下跨度为输出亮度 P95−P05，使用 0–255 码值。完整记录另含 0.35 强度、逐图指标与三个尺度同时做 50% 特征插值的结果。

| 组别 | 初始化 / 排序 | 空气 L1，step 0 → 10 → 50 | 空气余弦 | 强失真余弦 | 水下余弦 | 水下亮度跨度 |
|---|---|---|---:|---:|---:|---:|
| A | 构造器 / 旧 | .5615 → .4008 → .3325 | .6823 | −.2533 | −.1933 | 83.51 |
| B | 构造器 / 作者 | .5615 → .3991 → .2981 | .7500 | −.3450 | −.2604 | 89.12 |
| C | 工厂 / 旧 | .5583 → .4093 → .3257 | .6774 | −.2851 | −.2552 | 84.30 |
| D | 工厂 / 作者 | .5583 → .4054 → .3145 | .7008 | −.2721 | −.2798 | 81.60 |
| 旧 G · Epoch 100 | 固定参照 | .0158 | .9991 | −.4210 | −.4261 | 80.24 |
| 作者发布 SAD | 固定参照，训练沿革未知 | .0144 | .9993 | .1513 | .9971 | 160.34 |

**图像观察**　四组能勾出宇航服领口、猫眼、潜水员脚蹼等轮廓，但空气图上的肤色、毛色与平滑区域仍有红紫色纹理。强失真探针与真实水下输入均触发明显异常响应。对输入进行三尺度特征插值后，四组仍带相似伪色。两个成熟权重都能重建空气照片，在水下样本 39 上却给出明显不同响应。单看某个水下余弦或平均亮度跨度无法判断先验是否可用。[同一视野的图像对照](../runs/stage1-four-arm-50-02/probe-comparison.png) · [D 组两图逐项数据](../runs/stage1-four-arm-50-02/D/probe_050/scores.json)

**判断**　改变排序后，构造器组空气 L1 降低 .0344，工厂组降低 .0112。改变初始化的方向随排序而变；当前样本不支持“工厂初始化普遍更好”。三张空气训练图、两张空气探针、单一种子与 50 步限制了外推。B 在这两张图上的误差最小；D 有最直接的备份代码依据。两者都未达到可交接的空气重建质量。

## 权重与下一次运行

VGG19 SHA-256 为 `dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44`；旧 Epoch 100 为 `5fc14710bd841e9055973af9b6219a6027beb0a6c7a218399e9991b0d8a8e215`；作者公开 SAD 为 `0d66726fbf23257dead2328bd41afa90fcc145cdc5a41b9d4585a80315c1b63b`。两个成熟 G 仅用于探针。路径与摘要保存在[旧权重记录](../runs/stage1-four-arm-50-02/old_epoch100/source.json)和[公开权重记录](../runs/stage1-four-arm-50-02/released_SAD/source.json)。

**计划**　在真实 Flickr2K HR 目录准备互斥的训练、探针清单，各行一个相对文件名。以下命令要求三个环境变量分别指向实际 HR 目录、训练清单和恰含两张图的探针清单（与两张水下探针对应）。它沿用相同的四组、逐批像素核验及诊断，最大学习步数受入口限制为 100，输出目录独占。先比较在更多真实空气训练样本上能否降低伪色、稳定保留细节，再考虑增加探针、复核多个种子与正式日程。作者实际初始化参数及 batch 定义仍待确认。

```powershell
Set-Location D:/Research/HSRUIE-author-v2
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$py='D:/Miniconda3/envs/hsruie/python.exe'
$runDir='runs/stage1-flickr-abcd-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$params=@(
  '--water-root','D:/Research/UVTD/Raw','--air-root',$env:FLICKR2K_HR,
  '--air-manifest',$env:FLICKR2K_TRAIN_LIST,'--probe-air',$env:FLICKR2K_PROBE_LIST,
  '--probe-water','runs/author-v2-stage1-inputs/probe-water.txt','--air-source','Flickr2K-HR',
  '--vgg','D:/Research/HSRUIE/model_data/vgg19-dcbb9e9d.pth',
  '--old-g','D:/Research/HSRUIE/model_data/formal_eval/stage1_epoch_0100.pth',
  '--released-g','checkpoints/maps_cyclegan/latest_net_SAD.pth',
  '--output',$runDir,'--steps','100','--seed','20261203'
)
& $py -B compare_stage1.py @params
```

当前原始运行、权重及报告均留在本地。正式 50+50 轮训练和后续阶段尚未启动。
