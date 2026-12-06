# Stage 2 author-v2 训练协议

2026-12-06，P2.1 / P2.2。用户指定正式 Stage 1 D Epoch100 为 Stage 2 冻结生成先验的首试权重。Epoch20 备选，发布 SAD 为功能参照，旧 G 为历史基线。Stage 1 独立选权已结束。

## 重新核对的证据

**论文事实。** 重读《Task-Driven Underwater Image Enhancement via Hierarchical Semantic Refinement》（DOI 10.1109/TIP.2025.3647323）本地正式版的印刷 pp.46–47。III.C 式 (7)–(14) 规定独立 C/D、三尺度加和分离、内容解码、预训练 CLIP 的尺度 2–4、两项 identity 和最终权重 1/1/2/1。IV.A 给出 Stage 2 仅需 UVTD、Adam、batch 2、初始 1e−4、100+100 轮。随机 256 裁剪的原文直接承接 Stage 1 的数据说明，本次任务明确在 Stage 2 沿用。[论文协议索引](paper_protocol.md)

**源码事实。** 重新读取用户附带的作者历史备份 `cycle_gan_model_s2_test.py`，原件 SHA-256 为 `5d458efff7bfbd9493dff007c31eff3bdaf5de41766d02d0b9716c7e2108b184`。备份只作为证据。第 63–85 行先构造 E，再以 FE 工厂构造 ND、NC，随后加载 SAD 和 RN50。93–137 行读入 A/B、用 A 计算 Fu/Fc/Fd 及两次 G，CLIP 输入从 [−1,1] 转到 [0,1]，然后按标准均值和标准差归一化。140–163 行先求每层 mean L1 再求和，取 CLIP 的返回项 1、2、3（零基），Identity 权重为 1/2，另有 10 倍 `L1(Xc, real_B)`。附件的 CycleGAN 描述与硬编码权重路径仅用于追溯，其 Dataset、B 的来源和配对、论文最终运行参数、初始化参数及训练时 torchvision 版本均未认证。[P0 历史审计](author_v2_design.md)

| 项目 | 论文与备份的关系 | 本次生效决定 |
|---|---|---|
| C、D 结构 | 式 (7) 提到六个残差块；备份工厂实例化 FE，实际是每尺度六块、每个 FE 共 18 块 | E → D 工厂 → C 工厂 → G → CLIP。保留公开 FE 三分支，每个 9,300,480 参数。normal(0,.02) 是沿用 author-v2 的显式选择，历史启动值未知。CUDA 路径先移设备再初始化，移除一层 DataParallel 包装后保留同一张量。 |
| 训练图 | 式 (7)、(9)、(12) 与备份的两次解码匹配 | Fu=E(Xu)，Fc=C(Fu)，Fd=D(Fu)，Xc=G(Fc)，Fidt=E(Xc)，Xidt=G(Fidt)。恒等分支没有再经过 C。 |
| CLIP 层 | 式 (10)–(11) 写尺度 2–4，未给 ResNet 模块名；备份直接解包零基 1/2/3 | 公开 RN50 实际返回 stem relu3、layer1、layer2、layer3、layer4 经过 attention pool 的向量。正式取 layer1/2/3。旧版取空间 layer2/3/4，仍可通过旧入口运行。 |
| CLIP resize | 备份调用 tensor Resize(224,224)，未显式固定插值和抗锯齿 | 明示 bilinear、align_corners=False、antialias=False，匹配本地 torchvision 0.15.2 的 Tensor Resize 默认行为。旧版 bicubic/antialias=True。CLIP 输入 rescale 及 mean/std 沿用备份。 |
| 冻结与精度 | Fig.2 支持冻结先验；备份的 Adam 仅收 NC/ND，不能据此证明其他模块当时完全冻结或使用 eval | E、G、CLIP requires_grad=False + eval（包括 buffers）；仅固定 Xu 目标使用 no_grad。生成路径保留 autograd。FP32，TF32 关闭。C/D 训练时 train、探针时 eval。 |
| 四项损失 | 式 (14) 是 1/1/2/1；备份是 1/1/1/2 外加 10 倍重建 | 显式 `paper` 使用 1/1/2/1；`identity-ablation` 仅换为 1/1/1/2。每尺度先按元素及 batch 求 mean L1，再跨尺度加和，两条 identity 分支均可反传。B 项维持待确认。 |

源文件位置见 [FE 与 SAD](../models/DenseNet.py#L207)、[工厂与初始化](../models/networks.py#L70)、[VGG19](../models/vggloss.py#L13)、[RN50 五项返回](../CLIP/clip/model.py#L138)、[encode_image](../CLIP/clip/model.py#L340)、[legacy Stage 2](../stage2.py)、[Stage 1 训练](../train_stage1.py)、[Stage 1 恢复及评价交付](author_v2_stage1_server_handoff.md)。

## 生效目标及可比性

```text
sep  = Σ_l mean(abs(Fc_l + Fd_l − Fu_l))
clip = Σ_j mean(abs(CLIP_j(Xc) − CLIP_j(Xu))), j ∈ {layer1,layer2,layer3}
idt1 = Σ_l mean(abs(Fidt_l − Fc_l))
idt2 = mean(abs(Xidt − Xc))
paper             = sep + clip + 2*idt1 + idt2
identity-ablation = sep + clip + idt1 + 2*idt2
```

C 接收四项梯度，D 只接收 sep；去掉恒等生成侧会改变 C 的导数，即使直连侧仍可产生非零梯度。CLIP 层与预处理不一时，legacy 与 author-v2 的 total 和 clip 绝对量值无法直接比较。两入口使用独立的 checkpoint 合同。新入口支持 Stage 1 epoch 训练包 `G`、旧 G 训练包及发布 SAD 裸 state，严格校验名称与形状。完整包验证输入 VGG 的来源摘要。局部诊断 G 的数值行为限于所用权重。

## 实施和验收顺序

1. 独立实现新模块，用合成测试复核两套目标、预处理、FE 工厂行为、冻结及 G 格式，保留 legacy 原代码。
2. 独立入口执行单域预检、按 epoch 洗牌随机裁剪、轮末保存完整 state/Adam/Scheduler/RNG、严格恢复、固定探针独立评价。正式全域每轮 5380/2=2690 步。与 Stage 1 使用同一线性离散调度：轮末 step；初始 100 轮用 1e−4，第 101 轮内仍用 1e−4，第 102 轮首次降低，末轮用 1e−6，末轮保存的 scheduler LR 为 0。
3. 用本地现有 UVTD Raw 和兼容 SAD 验证真实 E/G/C/D/RN50、各层梯度、参数更新与冻结，首批逐损失检查并保存同一固定探针的 Step0/1/10/50。D-11 反射预填充沿用既有工程选择，只用于已定义短边尺寸。
4. 记录本地局限，提供已核对接口的服务器命令。正式 D Epoch100 真实加载与 GPU 现场验收在服务器执行权限另行确认后完成。
