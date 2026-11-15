# Stage 3 独立实现、数据处理与梯度验证

日期：2026-11-15（Asia/Shanghai）。实现/测试 run：`stage3-build-20261115-01`；本地全量颜色检查 run：`stage3-labelcheck-20261115-01`。源码基线 HEAD：`fb2c67700d1ec5806f1e3c4c809d5bc92f57345d`，分支 `repro/stage1`。

**当前结论：独立训练链已实现，CPU合成测试与原架构32×32梯度诊断通过；尚未完成正式Stage1/2权重的256×256真实数据Smoke，不能开始正式训练。** 本地剩余5379张标签全量颜色检查通过，服务器副本未核验。

## 1. 授权、证据与假设

用户批准[设计方案](superpowers/specs/2026-11-15-stage3-design.md)，明确回复“批准此方案，继续实现及CPU测试”。批准：原模块直接复用、LOW-on、Raw两种D-11尺寸reflect16、Mask新增边界ignore255、T输入可微`(Xenh+1)/2`、暂以作者normal(.02)随机初始化T。没有批准正式训练或自动确定train/val划分。

| 分类 | 本次采用内容 | 证据/边界 |
|---|---|---|
| 论文事实 | 浅DEM、中DEM+SEM、深SEM，经G到U-Net，仅CE | 印刷p.45 Fig.2、p.46–47 III.D/Fig.3–4、p.47式(15) |
| 论文事实 | Adam、batch2、lr1e-4、50固定+50衰减 | p.47 IV.A；具体离散scheduler和Adam betas未明确 |
| 源码事实 | Mynet调用LOW、MIDDLE、FEM、SAD | models/DenseNet.py:11–31；旧cycle_gan_model.py:109–121旁路LOW |
| 源码事实 | HDE末端1×1、MEEM stride1、SEM输入残差/scale1、中层.5/.5 | models/FEM.py:5–287；保留与论文图示/正文差异，不作结构修正 |
| 源码事实 | 主Unet的VGG16 backbone、8类工厂选项、原始logits | unet_test/nets/unet.py:24–78、vgg.py:67–76、models/networks.py:164–168 |
| 源码依据的工程选择 | Adam betas(.5,.999)，新增强模块/T normal(0,.02)、bias0 | cycle_gan_model.py:85–86、networks.py:70–129；不宣称论文明确指定 |
| 用户确认的工程适配 | C冻结、T更新；Stage3同步crop256、精确reflect与边界ignore255、候选八色ID | 不是作者公开闭环训练已证实协议 |
| 工程重建假设 | (Xenh+1)/2桥接到T，无额外标准化/clamp；无可靠VGG16时T随机 | 作者任务数据仅/255（unet_test/utils/utils.py:39–41），没有实际增强→T闭环可证明完整输入协议 |

本次重新读取本地论文印刷p.45–47，文件SHA-256 `7824c43bc1149c6f8b537c213816b42777b79d32b3696be3f6ad191eac209803`。作者代码历史固定commit及差异详见原有[Stage3审计](stage3_audit.md)，该未提交文档本次保留未改。技术测试通过不等于论文指标复现。

## 2. 文件清单和真实Forward

全部为新增文件；未修改Stage1/2、原始models、train.py/test.py或旧文档：

| 文件 | 职责 |
|---|---|
| [data/stage3_dataset.py](../data/stage3_dataset.py) | 八色严格解码、2261排除、颜色门禁、配对预处理和同步crop |
| [stage3.py](../stage3.py) | 来源检查、原模型构造、冻结/CE/梯度/optimizer、完整epoch checkpoint |
| [train_stage3.py](../train_stage3.py) | 独立data-check/source-check/smoke/train，唯一run和来源日志 |
| [tests/test_stage3.py](../tests/test_stage3.py) | 25项数据、数值、来源、冻结/梯度/更新、恢复、LR测试 |
| [tests/test_stage3_cli.py](../tests/test_stage3_cli.py) | 7项入口、门禁、输出保护及合成256 Smoke测试 |
| 本文、[设计](superpowers/specs/2026-11-15-stage3-design.md)、[计划/ledger](superpowers/plans/2026-11-15-stage3.md) | 已批准决策、实施记录、验证范围和待办 |

完整新增文件Diff：[delivery.patch](../runs/stage3-build-20261115-01/delivery.patch)。源文件保护和交付指纹：[delivery_manifest.json](../runs/stage3-build-20261115-01/delivery_manifest.json)；[可复现脚本及审查记录](../runs/stage3-build-20261115-01/provenance.json)。run目录在.gitignore中，交付/迁移时需单独保留，不等于已commit。

```text
Xu [-1,1]
  ├─ no_grad: original VGG19 E → original FE C → Fc1/Fc2/Fc3
  ├─ LOW(Xu,Fc1)                          → Fe1
  ├─ MIDDLE(Xu,Fc2): .5 DEM + .5 SEM      → Fe2
  └─ HIGH3(Fc3): original FEM/SEM         → Fe3
Fe1/2/3 → frozen original SAD G* [autograd retained] → Xenh
Xenh → (Xenh+1)/2 → original VGG16 Unet T → 8-class logits
logits + Long labels → mean CE over original valid pixels → backward
```

实现对应 `stage3.py:118` Stage3、`:150` build_model。没有复制DEM/SEM/U-Net，没有接入D/CLIP/GAN/额外loss。LOW-on与原发布默认LOW-off的计算行为不同，不能合并比较结果或声称旧发布路径已被修改。

### Tensor shape合同

| 张量/位置 | batch2、256输入 |
|---|---|
| Xu | `[2,3,256,256]` FP32 [-1,1] RGB |
| label / valid | `[2,256,256]` long / bool；有效ID0..7，新增边界255 |
| Fu/Fc/Fe | `[2,64,256,256]`、`[2,128,128,128]`、`[2,256,64,64]` |
| LOW MEEM三组/concat | `[2,32,256,256]`各三组，concat96通道，恢复64 |
| HIGH2.low MEEM三组/concat | `[2,64,128,128]`各三组，concat192，恢复128 |
| HIGH2.high SEM分支/权重 | 三个`[2,64,128,128]`，权重`[2,3,1,1]` |
| HIGH3 SEM分支/权重 | 三个`[2,128,64,64]`，权重`[2,3,1,1]` |
| Xenh / T输入 | `[2,3,256,256]`，SAD tanh [-1,1] / 桥接[0,1] |
| T VGG16五级特征 | 64×256²、128×128²、256×64²、512×32²、512×16² |
| T四次解码 | 512×32²、256×64²、128×128²、64×256² |
| logits | `[2,8,256,256]` FP32，无softmax |

256表为源码合同和合成CLI形状检查；原始全架构本次实测为32输入，见第6节，不能把表中全部shape宣称为正式权重256实测。

## 3. 标签协议、排除与预处理

`data/stage3_dataset.py:24` decode_mask先检查整张原生RGB（P/L不自动转换），八色精确映射：黑0、蓝1、绿2、青3、红4、品红5、黄6、白7。内部名称Class_0..Class_7，候选语义未获UVTD官方认证。未知RGB按实际像素统计报错，包含路径/颜色/数量；不能靠裁剪隐藏坏像素、近似匹配、转灰度、量化或改为ignore。

`EXCLUDED_SAMPLE_STEMS={'2261'}`是唯一获准排除。mask存在或已由用户删除均可，记录存在状态和原因；不读取它的RGB内容。清单显式包含2261时报错，防止无意改变指定清单。Raw/Reference等同名文件不动。本地2261仍存在，**本次未执行删除**。

| 原尺寸(W×H) | Raw操作 | Label操作 |
|---|---|---|
| 352×224 | 上下各16真reflect | 原始ID向下平移16；上下新增区填255 |
| 224×352 | 左右各16真reflect | 原始ID向右平移16；左右新增区填255 |
| 其余两边均≥256 | 不padding | 不padding |
| 其他短尺寸 | 报错 | 不自动修复 |

随后只采一次`x,y`，同步裁剪Raw、label、valid到256。Raw按既有ToTensor/Normalize等价顺序转FP32 [-1,1]；label保持long，valid为bool。metadata记录原始/padded尺寸、四边padding量、策略、ignore与crop坐标。没有默认resize、flip、颜色增强，不写磁盘原图。独立resize_pair helper只为明确/测试插值合同，Raw BICUBIC、mask NEAREST，默认Dataset不调用。

ignore255是用户批准的**工程边界值**，不是第9类，更不是白色RGB。CE采用`logits.permute(...)[valid]`与`target[valid]`计算，分母是有效原像素数量；等价有效像素mean CE。全部无效batch、越界ID、shape/dtype不匹配、非有限logits/loss均报错。仅无效位置logits的CE直接导数为零；卷积感受野仍可使reflect输入间接影响有效logits。

### data-check与各模式门禁

- `data-check`：完整剩余semantic域的数量、RGB、颜色和解码检查，默认应为5379；不加载模型，也不重新做全部Raw/Mask配对审查。标签颜色通过不等于源权重/划分/全部训练条件都通过。
- `source-check`：仅检查真实Stage1/2包及独立Stage2 effective_config；未构造模型，不宣称其已完成forward/strict网络加载。
- `smoke`：显式至少2个唯一成员的清单；检查每个清单label与实际Raw/Mask同步crop、尺寸、值域，后续只消费1个batch。不会从全域报告自动生成/过滤清单。
- `train`：完整剩余5379标签颜色门禁；用户显式train/val清单须不相交且覆盖剩余集合，并附split来源说明。没有自动划分或借清单隐藏坏标签。实际Dataset访问检查所读pair原尺寸，不引入额外全量配对审计。

## 4. 权重、初始化和配置一致性

`stage3.py:53` read_sources执行：

1. 校验实际Stage2文件SHA为预期完整64位，默认采用用户给出的`56884718dbe398d1b737f8acef5049dbadf7c7361bb2884cd3dc30990f943b1d`。
2. Stage2须train、epoch200、step538000、100+100、diagnostic_stage1=False、既有Stage2 code_version；独立effective_config.json的`training`对象与包内effective_config完整比较，失败报告字段路径和值。
3. 规范化只做Path→str、tuple→list、字符串子类（例如TorchVersion）→普通str、字典键排序独立比较。**不移除不匹配项，不把任意数字/布尔/字符串强行互转。** TorchVersion与JSON字符串类型差异已用失败→通过测试复现；未取得实际服务器配置，不能据此断言历史`effective_config_match=false`已解释或解决。
4. 实际Stage1 G/VGG SHA必须等于Stage2 config中的来源完整SHA；Stage1自身须完整训练包、train、epoch100、50+50及匹配VGG。C/G所有state值检查有限。
5. build_model把`G`严格加载SAD、`C`严格加载FE；显式VGG19路径/device加载E，不改key、不做权重转换。

用户文档的Stage1哈希只有49位，本次不补造缺失字符。可以通过已验证完整Stage2文件中记录的G完整来源SHA与实际G文件相互绑定；不能把49位当SHA验收。Stage2哈希是完整64位。

原U-Net工厂先加载VGG16再整体初始化存在覆盖风险。本实现显式`pretrained=False`避免硬编码下载/路径；初始化LOW/HIGH2/HIGH3/T后，如提供`--vgg16-weights`，最后strict加载T.vgg.features，后续不再初始化。若不提供，明确记录随机初始化。VGG19额外feature键/shape不能作为VGG16strict加载通过，已有定向测试。原U-Net无BN的VGG16卷积路径保留，classifier/avgpool由原VGG16构造器删除，不参加训练。

E/C/G来源变化或预处理、代码、软件、数据、ignore等有效配置变化均不能静默续训。Stage3专用checkpoint和旧Stage1/2格式不互用；冻结E/C/G不重复写每轮权重，通过外部已校验源重建。

## 5. 冻结、优化器、日程与恢复

| 模块 | requires_grad | 模式 | autograd/更新 |
|---|---|---|---|
| E / C | False | 强制eval | 冻结前缀no_grad；不更新 |
| G* | False | 强制eval | 保留Fe→Xenh输入导数；不更新 |
| LOW | True | train | CE更新 |
| HIGH2.low / HIGH2.high | True | train | 分别检查DEM/SEM梯度及更新 |
| HIGH3 | True | train | CE更新 |
| T全部VGG16 backbone及decoder | True | train | CE更新 |

optimizer4组分别命名LOW/HIGH2/HIGH3/T（`stage3.py:179`）；参数对象集合和数量检查排除重复、遗漏和冻结参数。每组独立列入Adam，全部lr1e-4、betas(.5,.999)，其他PyTorch默认值写入有效配置。没有AMP、TF32或compile。

复用Stage1 scheduler，无改动。所有batch更新完成才step；100轮内实际使用lr：轮1–51=1e-4、轮52=9.8e-5、轮100=2e-6，完成100后归零。该离散边界是已测工程约定，最后一轮确有更新，不是提前零lr。

Stage3包字段：stage/code_version/mode、LOW/HIGH2/HIGH3/T state、optimizer、scheduler、completed_epoch/global_step、Python/NumPy/Torch/CUDA RNG、完整关键effective_config（源路径/SHA、源码指纹、软件、标签/排除/预处理、split/manifest等）。每完成epoch独占保存`epoch_NNNN.pth`，只支持epoch边界恢复；smoke为epoch0，不可恢复成train。新run目录和JSON/log/checkpoint均exclusive创建，旧产物不覆盖；新输出目录不纳入续训身份。未写任意batch中断恢复。

CPU恢复测试实际比较参数、输出、Adam状态、scheduler、RNG抽样及下一次更新；进一步在Stage3Dataset三张合成图上测worker0/1，比较下一轮shuffle顺序、crop metadata、Xu/target、loss和最终模型/optimizer/scheduler，均精确相等。CUDA RNG/跨设备恢复虽有既有接口，**本次未实测**。

Train当前只消费用户指定train集，记录val清单，未实现验证指标驱动的选模/早停；本任务不需要、也没有用val或SUIM TEST选结构。正式训练前仍须明确验证用途及独立评价边界。

## 6. 实测梯度路径与Smoke层级

反传路径：`CE → T → (Xenh+1)/2 → Xenh → frozen G* → Fe1/2/3 → LOW / HIGH2.low / HIGH2.high / HIGH3`。E/C停止建图不影响后续增强模块对自己参数求导。

### 已有实际验证

| 实验事实 | 验证内容 | 不覆盖的范围 |
|---|---|---|
| 合成单元测试 | 四分支/T每参数梯度非None/有限、每组非零，G输入三Fe与Xenh非零导数；E/C/G冻结且buffers不变；实际Adam更新 | 不是正式权重/原模型256验证 |
| 错误注入负例 | G输出detach、MIDDLE任一路遗漏、optimizer漏参数均被拒绝；未知色、非有限CE等拒绝 | 不声称穷尽所有错误 |
| 合成CLI 256 batch2 | 三尺度合同、五组更新、冻结state精确不变、模型输出/optimizer/scheduler/RNG恢复 | builder为轻量替身，不是实际VGG/正式C/G来源 |
| **原始全架构CPU32 batch2** | 真VGG19、原FE/SAD/DEM/FEM/主Unet；CE反传、全五组梯度/更新、E/C/G state精确不变 | C构造器随机、G normal随机，T随机；**不是正式Stage1/2权重，不是256验收** |

原架构CPU32 run使用seed20261115、torch线程2，2026-11-15 **14:05:23–14:05:28（Asia/Shanghai）**，5.160秒；VGG SHA `dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44`，CUDA未初始化。实测CE=2.079439163208008。

以下全部来自[原架构实测JSON](../runs/stage3-build-20261115-01/original-architecture-cpu32.json)，不是估算：

| 分支 | 参数梯度L2 | 更新的参数Tensor数 |
|---|---:|---:|
| LOW | 0.0002995602992991854 | 45 |
| HIGH2.low | 0.000034027901898221584 | 45 |
| HIGH2.high | 0.00004402570694227981 | 32 |
| HIGH3 | 0.00015121939562638605 | 32 |
| T | 0.02617240866223006 | 44 |

Fe1/2/3输入梯度L2分别为2.523263271406894e-6、8.179990649199053e-7、1.5078731609684844e-6；Xenh为4.2489539052298215e-6。原架构实测Fe为`[2,64,32,32] / [2,128,16,16] / [2,256,8,8]`，logits`[2,8,32,32]`。每参数梯度非None且有限不等于每元素都必须非零，ReLU零梯度不靠放宽模块整体断言掩盖。

### 仍未验证

正式Stage1 G与Stage2 C来源包没有在本次已检查的本地model_data/checkpoints/runs目录中找到；未据此断言整机不存在。此前SSH认证不可用，本次没有再次连接或操作服务器。**真实正式权重256×256单batch、服务器内存/显存、GPU/CUDA恢复均未执行。** 历史用户报告的Stage1/2成功不能替代本次Stage3真实验收。

## 7. 全量标签检查与完整测试结果

本次新版CLI实际在本地`D:/Research/UVTD/semantic_labels`运行全量检查：

- 2026-11-15 14:04:37–14:06:42（Asia/Shanghai），CPU。
- 显式排除2261（仍存在）后：**5379读取有效、0错误、0未知像素**；4,346,669,056个原始像素。
- 全5379个标签SHA与之前独立审计一致，逐类像素总量也一致。没有重新枚举Raw配对或修改原件。
- [完整data_check.json](../runs/stage3-labelcheck-20261115-01/data_check.json)、[来源/命令/源码快照](../runs/stage3-labelcheck-20261115-01/run.json)、[结束记录](../runs/stage3-labelcheck-20261115-01/end.json)。**服务器未核验。**

完整测试命令（子进程CUDA_VISIBLE_DEVICES为空，OMP/MKL线程2）：

```text
D:/Miniconda3/envs/hsruie/python.exe -B -m unittest discover -s tests -v
```

**110通过，0失败，0跳过：原Stage1/2共78项全部保留通过＋Stage3新增32项。** 最终测试2026-11-15 14:09:15–14:09:36（Asia/Shanghai），unittest计时19.749秒，子进程总21.099秒。环境Python3.8.20、torch2.0.1+cu118、torchvision0.15.2+cu118、NumPy1.24.4、Pillow9.4.0；实际CPU，无CUDA初始化。

[完整110项输出](../runs/stage3-build-20261115-01/all-tests-final.txt)、[最终测试记录](../runs/stage3-build-20261115-01/all-tests-final-record.json)。初始缺模块RED、CLI RED、TorchVersion表示差异RED、finite logits导致CE溢出的RED均保留在同run；最终实现不改变有限正常输入下的CE定义。原模型带有torchvision pretrained、meshgrid indexing弃用警告，沿用旧源码未抹除警告。测试中预期argparse拒绝/错误注入的日志不是最终失败。

只读独立代码审查未发现Critical/Important缺陷。其指出的下一轮DataLoader恢复证据缺口已补充worker0/1实测，并在最终110项回归通过；没有删断言或修改旧测试。

## 8. 性能处理与数值影响

| 已做处理 | 数值与局限 |
|---|---|
| E→C前缀no_grad，每batch仅算一次 | 不需要该固定前缀输入梯度；未扩展到DEM/G/T；无跨crop特征缓存 |
| 直接复用模块，Stage3不构造CLIP/D | 不在CE计算图内，无模型数学删减 |
| 仅audit/smoke测量双精度梯度范数 | 正常train仍做完整有限/非零检查，避免每batch复制/归约诊断范数；不改loss/backward |
| CUDA时pin_memory与non_blocking；worker可配置、persistent=False | 数据传输/加载配置，不宣称有实测GPU加速；worker0/1恢复已测，其他worker数未逐项验收 |
| 只在epoch边界同步保存必要可训练state和优化器等 | 不重复保存冻结源，不异步写可变Tensor，不降低epoch保存频率 |

没有改原FFT公式、mask或stride，没有启用AMP/TF32/compile/DDP，没有改变batch、分辨率、训练日程或增加数据增强。没有GPU计时，因此没有量化提速结论。

## 9. 下一步服务器命令（未执行）

使用现有环境，在实际项目目录执行；每次RUN_ID使用全新值。先只做CPU标签颜色检查，不需要任何权重、不重新做全量配对：

```bash
cd /home/czy/projects/HSRUIE-reproduction
RUN_ID="stage3-data-$(date -u +%Y%m%dT%H%M%S)"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B train_stage3.py \
  --mode data-check \
  --raw-root /data/czy/datasets/UVTD_import/UVTD/Raw \
  --mask-root /data/czy/datasets/UVTD_import/UVTD/semantic_labels \
  --expected-label-count 5379 --ignore-index 255 \
  --output-root /data/czy/experiments/HSRUIE/stage3 --run-id "$RUN_ID"
```

随后设置**实际存在**的VGG19路径及Stage2独立effective_config.json路径；本次不猜测它们的位置。阶段权重路径采用用户任务所给值，但仍需服务器实际读取核验：

```bash
G1=/data/czy/experiments/HSRUIE/stage1/stage1-full-20261110T141401/epoch_0100.pth
C2=/data/czy/experiments/HSRUIE/stage2/stage2-full-20261111T155410/epoch_0200.pth
: "${VGG_WEIGHTS:?请设置实际VGG19权重路径}"
: "${STAGE2_CONFIG:?请设置该Stage2运行的实际effective_config.json路径}"

CUDA_VISIBLE_DEVICES='' python -B train_stage3.py --mode source-check \
  --vgg-weights "$VGG_WEIGHTS" --stage1-checkpoint "$G1" \
  --stage2-checkpoint "$C2" --stage2-config "$STAGE2_CONFIG" \
  --stage2-sha256 56884718dbe398d1b737f8acef5049dbadf7c7361bb2884cd3dc30990f943b1d \
  --output-root /data/czy/experiments/HSRUIE/stage3 \
  --run-id "stage3-source-$(date -u +%Y%m%dT%H%M%S)"
```

若config不一致，先审查failure.json的差异，不能加忽略开关继续。source-check通过也不代替下面模型验收。

Smoke清单由人工显式指定，至少2个不同有效样本，每行stem（例如39与406可覆盖已知短图/正常图；不是从data-check自动过滤生成）。不包含2261；请自行设置实际清单路径：

```bash
: "${SMOKE_MANIFEST:?请设置人工选定的至少两张样本清单}"
python -B train_stage3.py --mode smoke --device cuda:0 \
  --raw-root /data/czy/datasets/UVTD_import/UVTD/Raw \
  --mask-root /data/czy/datasets/UVTD_import/UVTD/semantic_labels \
  --manifest "$SMOKE_MANIFEST" --ignore-index 255 \
  --vgg-weights "$VGG_WEIGHTS" --stage1-checkpoint "$G1" \
  --stage2-checkpoint "$C2" --stage2-config "$STAGE2_CONFIG" \
  --stage2-sha256 56884718dbe398d1b737f8acef5049dbadf7c7361bb2884cd3dc30990f943b1d \
  --batch-size 2 --lr 1e-4 --fixed-epochs 50 --decay-epochs 50 \
  --num-workers 0 --seed 20261115 \
  --output-root /data/czy/experiments/HSRUIE/stage3 \
  --run-id "stage3-smoke-$(date -u +%Y%m%dT%H%M%S)"
```

这里没有提供或执行正式训练命令。CPU单batch也可用`--device cpu`；这不减少完整256×256合同。若显存不足，报告失败，不擅自降低分辨率/batch/精度。VGG16随机初始化已获准；若以后决定使用预训练，先确定权重来源/SHA，再显式传`--vgg16-weights`，视作单独的有效配置。

## 10. 正式训练前检查与最终回答

- [x] 独立训练链和原模块复用完成；旧Stage1/2及作者源码未改。
- [x] 八色、2261、同步crop/reflect/边界ignore及CE测试通过。
- [x] CPU合成完整梯度/更新/恢复、原架构CPU32实际梯度通过。
- [x] 本地5379张完整颜色检查通过，来源文件哈希与历史审计一致。
- [ ] 服务器剩余标签5379张全量颜色检查通过。
- [ ] 实际Stage2包与独立effective_config规范化一致，来源G/VGG完整哈希核验通过。
- [ ] 正式Stage1/2权重＋真实数据batch2/256 Smoke及恢复全部通过。
- [ ] 用户确定train/val划分、验证用途与评价独立性后另行授权正式训练。

**完整链是否实现：是。梯度是否实测：CPU合成及原架构32诊断是，正式来源256尚未。5379标签是否合规：本地全量是；服务器未知。是否可以正式训练：否。**

Stage1/2按用户背景已使用全部5380 Raw，Stage3排除2261不抹去此前可见性。在这些图像上的后续评价不能称为完全独立未见测试；SUIM TEST110张仍只用于最终评价。候选颜色表与类名不确定性没有因CE代码通过而消失，继续保留Class_0..7命名。完成本次CPU交付后停止，等待用户审查。
