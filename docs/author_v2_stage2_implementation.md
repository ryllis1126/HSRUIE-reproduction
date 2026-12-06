# Stage 2 author-v2 实施与本地验证

2026-12-06，P2.1 / P2.2。新版通过显式 `--protocol paper` 启动，另有 `identity-ablation` 单项权重对照。真实模型在本地 RTX 4060 Laptop 上完成 50 步 FP32，所有记录和图像已保存。正式首试 G 由本轮用户指定为 D Epoch100。本地短程使用发布 SAD，证据范围是实现、梯度和冻结检查。[设计与源材料](author_v2_stage2_design.md) · [服务器流程](author_v2_stage2_server_handoff.md)

## 实际修改

| 功能 | 实现与依据 |
|---|---|
| Forward 与工厂 | [stage2_author_v2.py](../stage2_author_v2.py#L132) 用公开 FE，E 后先构造 D 再构造 C，输入相同 Fu，身份链为 G(Fc)→E→G。对应论文 p.46 式 (7)、(9)、(12) 与备份 63–85、102–109 行。6 个 ResBlock/尺度、18 个/FE，单 FE 9,300,480 参数。工厂 normal(0,.02) 作用于卷积等公开初始化目标，FE 的 GroupNorm 沿用构造器 affine 初值。 |
| CLIP 与四项损失 | [预处理和前向](../stage2_author_v2.py#L33) 采用备份的 [-1,1]→[0,1]、bilinear224、align_corners=False、antialias=False、CLIP mean/std；选公开 RN50 的 layer1/2/3。旧 `stage2.py` 用空间 layer2/3/4、bicubic/抗锯齿。新版仍以单张量 mean L1 后跨尺度加和，`paper` 为 sep+clip+2×idt1+idt2，`identity-ablation` 为 sep+clip+idt1+2×idt2。[具体损失](../stage2_author_v2.py#L145) |
| 冻结与优化 | E/G/CLIP 参数冻结且 eval。仅 Xu 侧的 E、CLIP 计算固定目标时关闭 autograd。Xc、Fidt、Xidt 和生成侧 CLIP 保留图，Adam 只接收 C/D。继承原训练步中的参数归属、梯度和有限性检查。[Forward](../stage2_author_v2.py#L156) · [Adam 与训练步](../stage2.py#L149) |
| G 加载 | [严格加载器](../stage2_author_v2.py#L86) 校验参数键集合、shape 和数值有限性；支持正式 Stage 1 包、旧完整包、裸 SAD 及统一 module. 前缀。若有训练配置则核对该包与当前 E 的 VGG 摘要。必传 G 对应 SHA，记录文件格式、路径、epoch 和 step；裸 SAD 的轮号和步数留空。 |
| 训练交付 | [独立入口](../train_stage2_author_v2.py#L31) 提供 preflight、smoke、short、train、evaluate；训练保存完整模型状态、Adam、Scheduler、RNG 和实际配置；按轮末恢复或评价。历史 `train_stage2.py`、Stage 1 和 Stage 3 保持原有接口。 |
| 探针 | [诊断实现](../stage2_author_v2_diagnostics.py#L174) 使用固定中心裁剪，记录路径、摘要、坐标、Fu/Fc/Fd 的逐尺度统计、分离 L1、四图和其亮度/梯度/跨图差异。图像指标在 8 位 RGB 上计算，不拉伸对比度。 |

## 本地权重与运行

**实验事实。** 发布 SAD 的 180 个 state_dict 条目严格加载，SHA-256 `0d66726fbf23257dead2328bd41afa90fcc145cdc5a41b9d4585a80315c1b63b`。另用本地真实旧 G 完整包 `D:/Research/HSRUIE/model_data/formal_eval/stage1_epoch_0100.pth` 试验加载，180 个条目，epoch 100 / step 269000，文件 SHA-256 `5fc14710bd841e9055973af9b6219a6027beb0a6c7a218399e9991b0d8a8e215`，VGG 摘要匹配。已检查 author-v2、旧仓库、私人副本和 Downloads，未定位正式 D E100 本体。该文件的严格加载是现场预检项。

**实验事实。** 本地 `short50` 于北京时间 17:43:56–17:45:20 运行。PyTorch 2.0.1+cu118 / torchvision 0.15.2+cu118，RTX 4060 Laptop GPU，FP32、TF32 关闭，seed=20261206、workers=0、batch=2，完成 50 更新、100 张次、失败与跳过均为 0。训练图 8 张，固定探针 4 张（39、406、3533、2559），按路径及原始文件字节 SHA 均无重叠。每轮对本地短程清单洗牌、保留尾批、施行裁剪；诊断不推进 epoch scheduler。仍保留完整 100+100 配置。实际 argv、cwd、Git HEAD、源文件快照、初始权重、依赖和清单见记录。正式系列文件夹使用独立 `run-id`。[运行记录](../runs/stage2-author-v2-local-20261206/short50/run.json) · [生效配置](../runs/stage2-author-v2-local-20261206/short50/effective_config.json) · [结束记录](../runs/stage2-author-v2-local-20261206/short50/end.json)

本地评估前的初始化指纹（按排序键名、dtype、shape 和张量字节计算）如下。CPU 回归另在固定种子下逐张量比较实际工厂 D→C 构造。

| 模块 | 初始 state_dict SHA-256 |
|---|---|
| D | `d3b4031cbdf6e0be23e0303c7e2ce06c9d6102ca83819c82ec54c7d2f20ab702` |
| C | `f2d9fceacd745ee1af6f9119bbdfbd4013492fe7407c68dcb264e9ee2f81d406` |

## 真实前向和梯度

真实路径审计从首批训练图取一张 256×256 图分别求导，50 个 Adam 步均用两张真实图。Fu、Fc、Fd、Fidt 的三尺度都是 B×64×256×256、B×128×128×128、B×256×64×64。G(Fu)、Xc、Xidt 均为 B×3×256×256。RN50 的实际 FP32 前向通过 hook 对照返回张量身份，两条输入路径的五个槽按顺序为：

| 槽 | 实际模块 | 单图 shape（不含 batch） | 用于 loss |
|---:|---|---|---|
| 0 | stem relu3，avgpool 前 | 64×112×112 | 否 |
| 1 | layer1 | 256×56×56 | 是 |
| 2 | layer2 | 512×28×28 | 是 |
| 3 | layer3 | 1024×14×14 | 是 |
| 4 | layer4 后的 attention pooling | 1024 | 否 |

| 独立损失 | ∥∂L/∂Xc∥₂ | ∥∂L/∂Fc∥₂ 三尺度 | C 参数梯度 L2 |
|---|---:|---|---:|
| CLIP | .031668 | .005382 / 2.25e−5 / 7.64e−5 | 3.9866 |
| idt1 | .034953 | .011804 / .000642 / .000948 | 23.2379 |
| idt2 | .002939 | .000741 / 6.49e−6 / 5.19e−5 | .9371 |

在真实首批，idt1 经 Xc 的生成侧存在，idt2 到 Xidt、Fidt 的梯度也均有限非零。总 Loss 到 Fc 的逐尺度梯度为 .025527/.001704/.002473，到 Fd 为 .000482/.000676/.000961。50 步后 C、D 各 108/108 个参数张量有变化。E、G、CLIP 含缓冲区的完整指纹前后一致，均处于 eval 且无参数梯度。有限非零梯度只说明这些分支在检查点上参与优化。[逐项梯度](../runs/stage2-author-v2-local-20261206/short50/gradients.json) · [更新统计](../runs/stage2-author-v2-local-20261206/short50/parameter_updates.json) · [冻结后指纹](../runs/stage2-author-v2-local-20261206/short50/frozen_after.json)

## 固定探针输出

以下四步均值来自同四张探针，训练批次的逐步值另存。Xu 与 G(Fu) 在四个时间点的像素一致。短程第 50 步的训练批 total 为 6.8606，和下表固定探针的 7.4796 对应不同数据。相似度、视觉质量和优化 Loss 应分别解释。

| Step | sep | clip | idt1 | idt2 | total | Xc 亮度跨度 / 梯度幅值 / 跨图 RGB MAE |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 8.2850 | .7383 | 5.5386 | .0481 | 20.1487 | 214.41 / 14.59 / 94.84 |
| 1 | 7.7471 | .6909 | 4.9543 | .0361 | 18.3828 | 209.48 / 11.16 / 79.74 |
| 10 | 5.6519 | .5550 | 3.3552 | .0288 | 12.9462 | 73.65 / 4.69 / 31.23 |
| 50 | 3.2928 | .4352 | 1.8679 | .0157 | 7.4796 | 50.71 / 4.27 / 22.58 |

Step50 四张 Xc 亮度跨度为 37.72–64.63 码值。雕像、泳者、树枝和海龟仍保留部分轮廓，但出现共同黄褐色偏，跨图差值与亮度跨度收窄。3533 的直接 G(Fu) 接近灰色，Xc 可见部分枝条，也有明显偏色。Xidt 与 Xc 的视觉差异变小，与 idt2 的下降同向。当前证据只覆盖 50 步的实现诊断，失真解耦和正式 E100 条件下的行为仍需现场复查。

![四个固定探针跨训练步的图像对照](../runs/stage2-author-v2-local-20261206/short50/probe_steps_comparison.png)

[全步训练 Loss](../runs/stage2-author-v2-local-20261206/short50/metrics.jsonl) · [固定探针汇总 CSV](../runs/stage2-author-v2-local-20261206/short50/probe_step_summary.csv) · [Step0 完整探针](../runs/stage2-author-v2-local-20261206/short50/step_0000/probes.json) · [Step1](../runs/stage2-author-v2-local-20261206/short50/step_0001/probes.json) · [Step10](../runs/stage2-author-v2-local-20261206/short50/step_0010/probes.json) · [Step50](../runs/stage2-author-v2-local-20261206/short50/step_0050/probes.json)

## 验证与待验收范围

- 本地 hsruie 环境执行 `python -B -m unittest discover -s tests`，129 项全部通过。新版测试覆盖工厂顺序、逐张量一致性、两个 Loss 配方、CLIP transform、逐项梯度、严格 G 格式和轮末恢复。轮末恢复回归使用小模型，校验完整模型、Adam 状态、scheduler、Python/NumPy/torch CPU RNG、摘要拒绝篡改和独占写入。
- 服务器交接的 Bash 片段通过 `bash -n`，逐条解析 6 个命令并通过实际 `validate_args`。其中预检及 50 步短程以本地真实文件执行；正式 CUDA 轮末暂停/恢复及独立评价尚无现场运行记录。本地 50 步之后仅扩充 CLI 记录的依赖源码摘要和轮号读取上限，run.json 保存实际运行时快照。
- Stage 2 首试仍使用你指定的正式 D Epoch100。先核对 E100 的实际 SHA、加载与 E/G/CLIP 冻结，视短程探针中的颜色、边缘、近常量响应再作正式运行决策。作者 B 的真实含义、精确历史初始化与精度、最终发表版训练配置仍待原始资料确认。两种四项协议均不依赖 B。

[建议提交清单与经核验的服务器命令](author_v2_stage2_server_handoff.md)
