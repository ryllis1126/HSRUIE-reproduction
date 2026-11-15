# Stage 3 独立训练链设计（待确认）

日期：2026-11-15（Asia/Shanghai）。状态：用户明确回复“批准此方案，继续实现及CPU测试”。第5节推荐reflect/ignore255、第6节T桥接与随机初始化方案获准；正式训练及自动划分仍未授权。下文“待确认”描述保留为提出方案时的上下文，不覆盖此批准。

任务依据：用户提供的《HSR-UIE Stage 3：独立重建、数据处理与完整梯度验证》；沿用仓库 AGENTS.md。本文不修改既有 `docs/stage3_audit.md`，不改变 Stage 1/2、原 train.py/test.py、数据和权重。

## 1. 目标和边界

实现可严格加载 Stage 1 G、Stage 2 C、VGG19 E 的独立 Stage 3：E/C 冻结前缀 → 原始 LOW/MIDDLE/HIGH3 → 冻结但保留输入导数的 SAD → VGG16 U-Net → 八类 CE。用真实 backward 分别证明四个增强分支及任务网络的梯度和参数更新，并验证完整 epoch checkpoint 恢复。

只做 CPU 测试和获准的单 batch Smoke；不启动正式训练，不用测试集选结构，不自行创建 train/val split，不 commit/push/reset/切换分支。

## 2. 已核对的证据

| 类型 | 事实与依据 | 对实现的约束 |
|---|---|---|
| 论文事实 | 印刷 p.45 Fig.2、p.46–47 III.D/Fig.3–4、p.47 式(15)：浅层 DEM、中层 DEM+SEM、深层 SEM，经 G 到 U-Net/CE | 完整三级路径；只用 CE |
| 论文事实 | p.47 IV.A：Adam、batch2、lr1e-4、50固定+50衰减 | 每轮结束调度；最后一轮更新后归零 |
| 源码事实 | DenseNet.py:11–31 的 Mynet 调用 LOW；cycle_gan_model.py:109–121 则 LOW-off | 新 Stage3 LOW-on，保留旧发布入口，不把两者结果混称 |
| 源码事实 | FEM.py:184–239 HDE out_conv=1×1；:242–287 MEEM pool stride1 | 原样复用，明确与图示/正文差异 |
| 源码事实 | FEM.py:5–16 MIDDLE 两路0.5/0.5；:19–104 FEM 三分支、动态融合、输入残差及 scale=1 | 不重写或改权重系数 |
| 源码事实 | unet_test/nets/unet.py:24–78；vgg.py:67–76 | 复用主 Unet(num_classes=8, pretrained=False, backbone='vgg') |
| 源码事实 | networks.py:70–129、:164–168 先构造/加载U-Net，再整体初始化，会覆盖预训练卷积 | 独立构造；先初始化后显式加载，加载后不重新初始化 |
| 源码事实 | unet_test/utils/utils.py:39–41 只除255；增强 SAD 使用 tanh [-1,1] | 提案：可微 (Xenh+1)/2，无 clamp/额外标准化；属工程桥接 |
| 历史实验事实 | runs/stage3-label-audit-20261115-01：本地5380 RGB BMP，5379只含八色，2261为照片 | 用户明确排除2261；服务器未核验，不冒充新统计 |
| 用户决策 | 固定候选RGB编码；内部名称Class_0..Class_7，C/E/G冻结、DEM/SEM/T更新 | 不再要求用户重新设计结构；不宣称UVTD官方类别获认证 |

论文来源：本地桌面 `新/Task-Driven_Underwater_Image_Enhancement_via_Hierarchical_Semantic_Refinement.pdf`，15页；本次重新读取印刷p.45–47，SHA-256 `7824c43bc1149c6f8b537c213816b42777b79d32b3696be3f6ad191eac209803`。

## 3. 方案比较与选择

推荐且符合现有授权的是独立包装、直接复用作者组件。不复制 DEM/SEM/U-Net，不修改旧工厂。复制网络增加漂移风险；修补旧 CycleGAN 会触碰既有推理和日志写入流程，均不采用。需要确认的不是新网络设计，而是第5节监督边界及第6节任务网络工程适配。

## 4. 文件和接口

仅计划新增：

- `data/stage3_dataset.py`：严格RGB→Long ID、显式2261排除、同步crop/padding、标签全域检查、清单元数据。
- `stage3.py`：Stage3 wrapper、严格源权重/config检查、原始模块构造、CE、optimizer、逐分支梯度检查、epoch恢复。
- `train_stage3.py`：独立data-check/smoke/train；来源检查、独占run目录、有效配置、CPU/GPU单batch诊断；不调用原Options。
- `tests/test_stage3.py`、必要时 `tests/test_stage3_cli.py`：数据、来源门禁、梯度、冻结、更新、恢复测试。
- `docs/stage3_implementation.md`：实际实现和实测结果，不提前写通过。
- 本设计和实施计划；独立run内记录测试输出、命令、环境和来源哈希。

复用 `stage1.make_scheduler/rng_state/restore_rng/seed_everything/seed_worker`、`models.DenseNet.FE/SAD`、`models.vggloss.Vgg19_out`、`models.FEM.DetailEnhancement/MIDDLE/FEM`、`unet_test.nets.unet.Unet`。不调用 Stage2 forward、CLIP、D，也不接入其他loss。

## 5. 数据合同及尚待确认的边界

固定 `EXCLUDED_SAMPLE_STEMS={'2261'}`，记录存在/缺失及排除原因；即使该mask仍存在也不解码。只排除 Stage3语义样本，不操作任何原文件。除明确排除外，未知色、损坏、非RGB等必须失败；不静默过滤。

八色映射采用用户指定顺序0..7；白RGB(255,255,255)是Class_7，绝不是ignore。decode先严格验证整张原始mask（不能靠crop隐藏未知色），输出 `[H,W]` torch.long，并报告未知RGB、数量和路径。不转灰度，不近似/量化。

正常尺寸只作共享坐标随机crop256；Raw RGB→float32 [-1,1]。不默认resize、flip或颜色增强。测试若检验独立resize helper，Raw用BICUBIC、Mask用NEAREST，默认训练路径不调用它。

**推荐、尚待批准的短图方案**：严格沿用D-11两种尺寸；352×224 Raw上下reflect16，224×352左右reflect16，其他合法图不填充，其他未知短尺寸失败。Mask仅原图区域保留已解码0..7，新增边界使用显式命令行提供的ignore index（推荐255），并附有效区掩码；同一次crop作用于Raw/label/valid区。ignore值必须在0..7以外，不能由未知色触发。CE只对有效原始像素平均，全部无效batch失败；CE对无效区logits的直接导数为零。卷积感受野仍可使padding输入或中间特征影响有效logits，不能要求它们的边界梯度为零。正式默认不固定ignore；若未提供获批准策略，短图明确拒绝并输出待决信息。

备选是用布尔valid区选择有效logits做CE、不指定数值ignore；其有效像素归约与上述一致，但仍须获得短图监督协议批准，不把它作为绕过确认的手段。禁止直接反射label后把新增区域当真实监督。

Data-check扫描剩余语义标签、计数、RGB颜色、未知/损坏；不重新做Raw/Mask全量配对审查。Dataset对实际读取样本检查尺寸，防止伪对齐。Smoke显式至少2张清单，仅检查其所有成员；Train完整标签颜色门禁不能被清单隐藏。Train必须要求用户给定train/val划分协议及显式manifest，不能自动把5379当训练集；当前无正式训练执行授权。

## 6. 模型及初始化提案

E=原Vgg19_out，C=原FE，从正式Stage2['C']严格加载；G=原SAD，从正式Stage1['G']严格加载。E/C在no_grad内仅算一次，eval且requires_grad=False；G同样冻结/eval，但forward在autograd中。

LOW=DetailEnhancement(64,64,GroupNorm,ReLU)，HIGH2=MIDDLE()，HIGH3=FEM(256,256)；保留作者层级名称以便独立导出。拟沿用工厂normal(0,.02)、bias0初始化新增强模块，GN保持构造器默认；这是源码依据，不是论文明确初始化设置。

T=原VGG16主Unet，8 logits。没有可靠权重时显式`random`策略，按作者工厂normal(0,.02)初始化整网；不宣称预训练。若提供可靠VGG16权重，先初始化整个T，再只严格加载其features，校验完整键/shape/有限性和哈希，严禁加载后再初始化。不能把VGG19当VGG16。初始化模式必须显式记入config；无自动下载或猜测路径。

拟用 `(Xenh+1)*0.5` 对接T，无detach/uint8转换/clamp/ImageNet标准化。这是作者任务数据[0,1]约定和SAD[-1,1]间的工程适配，非作者闭环训练已确认事实。请与padding方案一起确认。

## 7. Tensor、冻结与梯度合同

256输入、batch2：Xu `[2,3,256,256]`；label `[2,256,256]` long；Fu/Fc/Fe分别`[2,64,256,256]`、`[2,128,128,128]`、`[2,256,64,64]`；Xenh及T输入`[2,3,256,256]`；logits`[2,8,256,256]`。

完整CE必须分别反传到 LOW、HIGH2.low、HIGH2.high、HIGH3、T；每组所有可训练参数梯度非None、均有限，组内至少有非零梯度且optimizer后组内有参数实际改变。ReLU使个别参数梯度可能为零，不编造“所有元素必须非零”断言。保存实际测得的梯度范数，不估计。

保留Fe三尺度、Xenh的梯度检查，证明G输入导数存在。再单独`autograd.grad`验证CE对各Fe及增强模块分支输出的有限非零导数，不能只凭G参数冻结或总loss有值判通过。覆盖故意detach/no_grad/optimizer遗漏负例。

E/C/G所有state_dict（参数及buffers）前后精确相等，requires_grad=False、eval、grad=None。T训练并进入optimizer。optimizer参数对象集合及数量必须恰好是LOW/HIGH2/HIGH3/T，无冻结参数/重复/遗漏。

## 8. 来源、effective_config及真实Smoke门禁

Stage1包至少含G/config/epoch/global_step/optimizer/scheduler/rng；正式来源要求train、epoch100、50+50、有限参数，并严格核对VGG哈希。

Stage2要求stage2/train、epoch200、global_step538000、100+100、diagnostic_stage1=False，C严格加载；检查其来源G/VGG哈希等于本次实际文件。Stage3不把作者latest NC/SAD或合成包冒充用户正式权重。

正式重建前读取Stage2包effective_config与独立effective_config.json（实际training子对象），规范化只允许Path↔str、tuple↔JSON list、键顺序；规范化后必须完整比较并给出差异路径和值。不删除未匹配项、不强转所有数字/字符串、不无依据忽略设备/来源/manifest等差异。若false仍为真实差异，阻止正式来源验收并报告。

用户文档中的Stage1哈希`5fc14710bd8419a6027beb0a6c7a218399e9991b0d8a8e215`只有49位，不能当完整SHA-256；Stage2哈希`56884718dbe398d1b737f8acef5049dbadf7c7361bb2884cd3dc30990f943b1d`是完整64位，作为预期来源指纹保留，仍须用实际文件核对。实现接受真实文件计算的64位SHA及独立来源记录，不补造缺失字符。当前仓库model_data/checkpoints/runs范围未找到这两份正式文件；也不能据此声称整机不存在。

真实Smoke必须用实际正式包及VGG，通过来源检查后单batch2、256完成forward/backward/update/recovery。若本地无包、SSH认证不可用，只交付可执行服务器命令/源审查脚本，标记真实Smoke未完成，禁止称验收通过；不创建假的accepted=true。

## 9. Optimizer、LR、恢复及输出保护

Adam lr1e-4，betas(.5,.999)沿用作者cycle_gan_model.py:85–86调用；其他默认值记录，是源码/工程依据，非论文明确值。100轮50+50，每轮所有参数更新完再scheduler.step；复用既有scheduler，轮1–51=1e-4，轮52=9.8e-5，轮100=2e-6，完成100后为零。边界测试包含最后一轮实际更新。

新Stage3包保存stage/schema/mode、LOW/HIGH2/HIGH3/T、optimizer/scheduler、completed_epoch/global_step、RNG、关键有效配置、冻结源路径及SHA、初始化/候选标签/ignore/排除/split/manifest/源码与软件指纹。不修改Stage1/2格式，不保存一个可被它们误加载的包。

只恢复已完成epoch；smoke epoch0包不能用于train恢复。恢复前严格核对有效配置；新输出路径不纳入训练身份。新run目录和全部JSON/log/checkpoint独占创建，不覆盖历史。故意扰动参数、optimizer、scheduler及RNG后恢复，比较完整状态、输出、下一次随机数/更新。

## 10. 性能及数值边界

只对E/C冻结前缀no_grad、每batch一次计算；不缓存跨随机crop特征。不加载CLIP/D，不改变CE图。聚合检查/日志scalar减少CPU同步，保持每项检查。默认worker0，持久worker关闭；可配置worker且记录，涉及RNG/恢复边界需测试。pin_memory/non_blocking仅显式CUDA启用并记录；不宣称实测提速。暂不改原FFT实现或缓存其mask，以减少结构差异。不开AMP/TF32/compile，不改变输入尺寸、batch或训练日程。

## 11. 验收与当前阻塞

先合成CPU测试数据合同/来源拒绝/CE方向/冻结/优化器/逐支路梯度/恢复；实际原模块另跑真实架构CPU小分辨率诊断（明确不是256验收），再在资源允许时做真实正式权重256单batch。不得用tiny替身结果冒充原模型梯度通过。

当前尚需：批准padding/ignore与T工程适配/初始化；正式Stage1/2包、完整SHA及Stage2独立effective_config；正式split仅训练前确定。服务器剩余标签颜色检查仍待执行（本地历史5379合法不代替服务器），真实Smoke未执行。

本设计获准前只进行材料核对和设计，不写模型实现。获准后按独立实施计划完成可独立完成的代码和CPU测试；没有正式源/监督协议则门禁阻止真实验收，不削弱断言。

## 12. 设计复核

已按brainstorming的builder-check流程由独立只读审查者复核，未发现额外必须向用户询问的设计问题。采纳其关于无效区logits梯度的精确表述；不把卷积感受野导致的间接影响错误认作ignore失效。审查没有运行模型/测试，不是梯度验收证据。
