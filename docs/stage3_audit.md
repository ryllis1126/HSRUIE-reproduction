# Stage 3 原论文、作者源码与当前工程审计

日期：2026-11-15（Asia/Shanghai）；审计 ID：`stage3-readonly-20261115-01`。

**结论：现有 E/C/G* 接口具备独立重建的基础，但目前不具备直接落实完整 Stage 3 训练方案的条件。** 必须先确定语义颜色解码/类别/ignore、LOW 与 HDE 等结构差异、任务网络初始化/输入适配，以及 Stage 3 划分与短图标签处理。确认这些事项后可实施独立入口，不需要修改 Stage 1/2。真实梯度、参数更新、显存和恢复留到实现后的 Smoke 验证，不能用静态审计冒充通过。

本次只新增本文。不修改 Python、权重或原数据，不安装依赖，不创建临时脚本/渲染文件，不连接服务器，不运行模型或训练，不执行 Git commit/push/reset/checkout/分支切换。论文图在内存中渲染查看；未重复检查5380张图片的完整配对关系。

## 0. 证据来源、版本与核查边界

- **当前源码事实**：开始时 `git status --short` 为空；分支 `repro/stage1`，HEAD `fb2c67700d1ec5806f1e3c4c809d5bc92f57345d`。开始时记录122个受跟踪/未忽略文件的 SHA-256，用于结束核查；记录保留在工具会话内存，没有额外落盘。
- **论文事实**：本地 `C:/Users/a1825/Desktop/新/Task-Driven_Underwater_Image_Enhancement_via_Hierarchical_Semantic_Refinement.pdf`，15页，SHA-256 `7824c43bc1149c6f8b537c213816b42777b79d32b3696be3f6ad191eac209803`。本次重新读取印刷p.45–47及p.56参考文献，在内存渲染查看 Fig.2/3/4。下文页码均为印刷页码。
- **作者源码事实**：本次读取 [gemyumeng/HSRUIE main](https://github.com/gemyumeng/HSRUIE/commits/main)，固定到 `397da5e492b309f5c1af4f64df73c5a647e038cd`。将15个关键文件与本地对照，仅规范化CRLF/LF后，文本全部一致：FEM、DenseNet、cycle_gan_model、networks、U-Net主类/CE/VGG16、两个任务Dataset/任务utils、unaligned_dataset、train.py、BaseModel、TrainOptions、BaseOptions。因此以下旧入口问题不是本地 Stage 1/2 重建引入的差异。
- **用户提供的实验背景**：Stage 1已完成100 epoch；Stage 2已完成200 epoch、global_step=538000、使用正式G，已做首轮技术验收。来源路径按本次任务文件采用：`/data/czy/experiments/HSRUIE/stage1/stage1-full-20261110T141401/epoch_0100.pth` 与 `/data/czy/experiments/HSRUIE/stage2/stage2-full-20261111T155410/epoch_0200.pth`。本次没有读取服务器文件或重新验收它们，不能将上述背景改写为本次新实验事实。
- **权重路径背景**：VGG19=`/data/czy/weights/vgg19-dcbb9e9d.pth`，RN50=`/home/czy/.cache/clip/RN50.pt`，项目=`/home/czy/projects/HSRUIE-reproduction`。本次没有加载或重算这些服务器权重的SHA。Stage 3不需要D/CLIP参与CE前向；仍需保留Stage 2来源记录以追溯C。
- **历史证据**：[Stage 2实现](stage2_implementation.md)、[梯度报告](stage2_gradient_path_report.md)中的78/78结果不是本次重跑结果。旧 `reproduction_status.md`、`known_issues.md` 中“阶段未完成/标签未定位”等较早记录不能覆盖本次用户背景和已定位标签；按任务限制不修改旧文档。
- **本次新数据检查**：仅CPU读取本地 `D:/Research/UVTD/semantic_labels/{1,1365,1366,39}.bmp` 的格式、尺寸、颜色和哈希，详见第4节。未转灰度、未生成标签、未执行全库像素/配对检查。

关键作者源码固定链接：[FEM](https://github.com/gemyumeng/HSRUIE/blob/397da5e492b309f5c1af4f64df73c5a647e038cd/models/FEM.py)、[两个包装结构所在DenseNet](https://github.com/gemyumeng/HSRUIE/blob/397da5e492b309f5c1af4f64df73c5a647e038cd/models/DenseNet.py)、[活动CycleGANModel](https://github.com/gemyumeng/HSRUIE/blob/397da5e492b309f5c1af4f64df73c5a647e038cd/models/cycle_gan_model.py)、[工厂与初始化](https://github.com/gemyumeng/HSRUIE/blob/397da5e492b309f5c1af4f64df73c5a647e038cd/models/networks.py)、[U-Net](https://github.com/gemyumeng/HSRUIE/blob/397da5e492b309f5c1af4f64df73c5a647e038cd/unet_test/nets/unet.py)、[CE](https://github.com/gemyumeng/HSRUIE/blob/397da5e492b309f5c1af4f64df73c5a647e038cd/unet_test/nets/unet_training.py)、[任务Dataset](https://github.com/gemyumeng/HSRUIE/blob/397da5e492b309f5c1af4f64df73c5a647e038cd/unet_test/utils/dataloader.py)。下文文件行号基于上述当前源码。

## 1. 当前实现存在性与 Stage 3 整体架构

**当前源码事实**：已检查仓库文件、模型工厂和训练入口，没有独立的 `stage3.py`、`train_stage3.py` 或 Stage 3 配对Dataset/完整恢复链。存在可复用网络组件和未完成的旧任务训练包装，不能将组件审查称作“完整 Stage 3 已实现并验收”。

**论文事实，p.45 Fig.2、p.46–47 III.D、式(15)**：

```text
Raw Xu -> VGG E -> C -> [Fc1, Fc2, Fc3]
                         |    |    |
                         DEM  DEM+SEM  SEM
                         |    |    |
                         +-> [Fe1, Fe2, Fe3] -> G* -> Xenh -> U-Net T -> CE(logits, mask)
Raw Xu -----------------> 浅/中层DEM的图像支路
```

浅层DEM、中层DEM+SEM、深层SEM是论文明确的层级分工。中层两模块如何精确加权、SEM输入残差、HDE卷积大小等须与源码逐项区分。

### 两个作者包装的实际差别

| 位置 | 实际数据流 | 能否视作完整 Stage 3 |
|---|---|---|
| `models/cycle_gan_model.py:109–121`，默认train.py/test.py的模型工厂路径 | E→NC/FE；`Fe1=Fc1`；`Fe2=HIGH2(Xu,Fc2)`；`Fe3=HIGH3(Fc3)`；SAD输出I_e | 不能：LOW旁路，未调用T、未接入mask |
| `models/DenseNet.py:11–31` 的 `Mynet` | E→FE；LOW(Xu,Fc1)、MIDDLE(Xu,Fc2)、FEM(Fc3)均调用；SAD输出图像 | 不能：只有增强图像forward，无T/CE/阶段冻结/恢复，且默认模型工厂不选择它 |

`models/__init__.py:25–45,54–66` 根据 `opt.model` 导入 `<name>_model.py`；不能因为Mynet里LOW-on，就宣称默认CycleGANModel也会执行LOW。也不能将LOW-off称为所有DEM都关闭，因为HIGH2.low仍运行。

Stage 3应消费Stage 1的G、Stage 2的C及同源VGG E；D和CLIP不是式(15)的组成部分。不要直接调用Stage2.forward/train_step，因为那会构造不同训练目标并管理C/D。

## 2. DEM 的真实结构

源码依据：`models/FEM.py:106–181` 的 DetailEnhancement/DetailEnhancement2、`:184–239` EdgeEnhancer、`:242–287` MEEM。下述均为**源码事实与静态shape推导**，未在本次运行forward。

### 2.1 外层图像/内容融合

- **LOW**：`DetailEnhancement(img_dim=64,feature_dim=64)`。Raw经3×3、stride1、padding1、bias=False卷积→GN32→ReLU，得到64通道原尺寸图像特征。
- **中层DEM**：`DetailEnhancement2(128,128)`。图像入口同样3×3/GN32/ReLU，但stride2，与Fc2的半分辨率对齐。
- 对图像特征I执行 `MEEM(I)+I`。对C特征执行独立3×3/GN32/ReLU。两者逐元素相加，再过两层3×3/GN32/ReLU，输出与对应C尺度相同的通道和分辨率（`:132–142,171–181`）。
- 活动融合是加法，不是被注释的外层concat；图像分支的外层 `+I` 和HDE内部残差都存在，不能只画一个attention块代替整个DEM。

### 2.2 MEEM：同分辨率的三组细节特征

令外层通道c=64或128、q=c/2。`in_conv` 为1×1(c→q)→GN32→Sigmoid→EdgeEnhancer(q)。其输出mid为第一组结果。

随后循环两次：mid经过AvgPool(3,stride1,padding1)→1×1(q→q)→GN32→Sigmoid；各次EdgeEnhancer(mid)与先前结果沿通道concat。最终为3q通道，1×1(3q→c)→GN32→ReLU恢复c通道。循环下一次使用的是mid变量，不是把所有concat结果再送入池化。

三组结果**空间尺寸相同**；源码没有在两次MEEM池化中下采样。论文p.46–47正文描述两个downsampling，Fig.3 AP未标stride；不能擅自把stride改成2，否则concat之前还需额外、未规定的对齐操作。

### 2.3 EdgeEnhancer/HDE：空间、频率及注意力

输入x为 `[B,q,h,w]`，LOW中q=32，中层DEM中q=64：

1. 空间分支：`edge=x-AvgPool2d(3,1,1)(x)`；输出 `[B,q,h,w]`。沿用源码零padding的池化边界，未换边界条件。
2. 频率分支：`fft2(x,dim=(-2,-1))`→fftshift→高通mask相乘→ifftshift→ifft2→取实部。mask中心为 `(h//2,w//2)`，半径 `min(h,w)//4`，权重 `sigmoid(10*(distance-radius))`，广播为 `[1,1,h,w]`。输出仍为 `[B,q,h,w]`，不是FFT幅值谱，也没有新的频域loss。
3. concat(edge,high_freq)为 `[B,2q,h,w]`，经1×1(2q→q)/GN32/ReLU融合。
4. attention来自**原输入x**的通道mean与max，concat为 `[B,2,h,w]`，7×7(2→1,pad3,bias=False)→Sigmoid，得到 `[B,1,h,w]`，乘在融合结果上。
5. `out_conv` 实际为1×1(q→q)/GN32/ReLU；最终 `enhanced_edge+x`。论文Fig.3此处标3×3，是明确结构差异。

`fftshift/ifftshift` 在源码未显式限定dims；二者都作用全部维度，而mask在B/C上共享。该对称排列在当前广播mask下可相互抵消，**不能仅凭默认dims就认定频率滤波错误**。明确dims可列为将来对照验证项，不能借审计擅改。`meshgrid` 未写indexing、mask每次构造属于P2候选，非已测得速度瓶颈。

### 2.4 初始化及未使用情况

`networks.define_G:158–168` 创建LOW/HIGH2/HIGH3后调用init_net/init_weights。当前默认 `init_type=normal, init_gain=0.02`（`base_options.py:37–38`），卷积/线性权重正态初始化、bias置0；该helper不重新初始化GN，GN沿用构造器默认。直接构造DetailEnhancement/MIDDLE会走PyTorch构造器默认，不能误称与工厂初始化相同。

DEM内部上述注册子模块均在其forward中调用；默认CycleGANModel未调用整个LOW才是关键旁路。Mynet会调用LOW。是否在新Stage3中启用它须单独决策，不修改现有LOW-off发布基线。

## 3. SEM 的真实结构

源码对应 `models/FEM.py:19–104` 的 FEM；`FEM` 是候选SEM，`MIDDLE` 是中层DEM/SEM组合，不依据名字把二者混淆。

令输入通道c、m=c/4，当前c=128或256、stride=1：

| 分支 | 操作 | 输出 |
|---|---|---|
| Local / branch0 | 1×1(c→2m)→3×3(2m→2m,pad1，末层无ReLU) | `[B,2m,h,w]` |
| Middle / branch1 | 1×1(c→m)→1×3(m→3m/2,pad(0,1))→3×1(3m/2→2m,pad(1,0))→3×3(2m→2m,dilation5,pad5，末层无ReLU) | `[B,2m,h,w]` |
| Global / branch2×branch | 一条1×1(c→m)→GAP→1×1(m→2m,bias=False)→Sigmoid得到门控；另一条1×1(c→2m)得到空间特征，两者广播相乘 | 门控`[B,2m,1,1]`；结果`[B,2m,h,w]` |

BasicConv的实际归一化是 `GroupNorm(out_channels//2,out_channels)`，并非BatchNorm；构造器bn参数不会选择BN。通常附ReLU，标relu=False的末层保留GN但无ReLU。

三分支concat为 `[B,6m,h,w]`→GAP→1×1(6m→3,bias=False)→Softmax(dim=1)，权重为 `[B,3,1,1]`。是每图每分支的标量权重，不是每个像素各自的三分支权重。

加权求和后为 `[B,2m,h,w]`，ConvLinear=1×1(2m→c)/GN/ReLU，再经名为shortcut的3×3(c→c)/GN/ReLU；**shortcut作用在前一步out上，不是原x的投影**。最后 `out=out*self.scale+x`，self.scale固定为1，传入的默认scale=0.1并未生效。self.relu被定义但未在forward调用，且无参数。Fig.4没有画出这个输入残差；不能自行删残差或改scale。

中层 `MIDDLE.forward:11–16` 为并行 `0.5*DetailEnhancement2(Xu,Fc2)+0.5*FEM(Fc2)`，不是DEM→SEM串联，也不是可学习权重。深层为单独 `FEM(256,256)`。

## 4. U-Net 与语义监督

### 4.1 实际类、backbone及输入输出

**论文事实**：p.47式(15)指定U-Net和CE，没有明确写VGG16 backbone、8类、任务模型权重或完整输入标准化。

**作者源码事实**：工厂 `models/networks.py:164–165` 的候选为 `Unet(num_classes=8,pretrained=True,backbone='vgg')`；主类 `unet_test/nets/unet.py:24–78` 默认参数却是21类、pretrained=False，也支持resnet50。应引用工厂和实际选择，不能把默认21类当作已经生效的作者配置。

VGG16由 `unet_test/nets/vgg.py:67–76` 构造，无BN；forward只用卷积features，classifier/avgpool被删除，因此分类器里的Dropout不参与该U-Net。五级特征通过四次双线性上采样、skip concat、两层3×3/ReLU解码，最后1×1输出**原始logits**，无softmax。输入RGB、256×256时，候选8类输出为 `[B,8,256,256]`，推导见第5节。

`unet_draw.py:79` 返回四个解码特征而非logits，不可替代主类；`unet_split.py`当前为空。resnet50是另一种可选backbone，不作为本次默认重建依据。

**预训练问题**：VGG16从硬编码 `/home/DATA_yuanbao/ym/Mynet1/unet_test/model_data/vgg16-397923af.pth` 加载，非用户提供的VGG19文件。工厂随后 `init_net→init_weights` 会再次初始化整个Unet的卷积，因此会覆盖刚加载的VGG16卷积权重。该问题是**若调用此工厂分支就会发生的源码顺序问题**，不是本次运行观察；旧CycleGANModel根本没有实例化netUNET。将来若选择预训练，必须确定初始化/加载顺序，并检查预训练层权重未被覆盖。

本次在仓库 `model_data/vgg16-397923af.pth`、`unet_test/model_data/` 未发现该任务backbone文件；不据此断言整机或服务器不存在。不得猜测其路径、下载来源或用VGG19替换。

**输入协议冲突**：原增强路径使用[-1,1]；独立U-Net Dataset的 `unet_test/utils/utils.py:39–41` 只除255，得到[0,1]，没有ImageNet mean/std。由于增强图像到T的forward未接入，作者实际采用哪种适配未被确认。候选是可微 `(Xenh+1)/2` 对接该[0,1]约定，但必须标记工程选择；不能转PIL/uint8/NumPy后送T，也不能无依据移用CLIP或ImageNet归一化。

### 4.2 本次实际Mask抽查

检查限定四个明确文件，不使用随机抽样、不重新盘点文件配对。它们均为真实BMP、RGB三通道，不是L/P索引图：

| 本地 semantic_labels 文件 | 尺寸(W×H) | 观察颜色 | SHA-256 |
|---|---|---|---|
| 1.bmp | 1280×704 | 黑/蓝/青/品红/黄/白 | `8c5d5514388ddf04e8df6f6eb4f5bdd2fbf2658790905eb1eac149e2162f1cf5` |
| 1365.bmp | 1920×1056 | 蓝/青/红/黄/白 | `ae468c2978caf53da4d845c31892db627ae2b141bae8fe513b6dff7e1504f9f5` |
| 1366.bmp | 1920×1056 | 黑/绿/品红/黄 | `414884fa36b876b22d8943df3eac7c8bcee582ef24efeec913e1d844fbcffb4f` |
| 39.bmp | 352×224 | 黑/青/黄/白 | `ee5c141e9a2d4c848f1df3c3f0454dfb9e1bf46664bfe1cb491a0050839259f4` |

并集为 `(0,0,0)`、`(0,0,255)`、`(0,255,0)`、`(0,255,255)`、`(255,0,0)`、`(255,0,255)`、`(255,255,0)`、`(255,255,255)`。四图未见其他颜色；**未证明全库不存在其他编码/无效像素，也不能仅凭颜色判定类名、类ID顺序或ignore**。白色不能因值含255就直接忽略。

本次查阅的 [UVTD官方仓库README](https://github.com/Underwater-Lab-SHU/UVTD/blob/main/README.md)（blob `f1ae6cee97a93253174d2ae3b8ae1e60d00bd59a`）只提供Raw/UIE资产说明与下载入口，没有在这份README中给出语义RGB→类名/ID或ignore表。原论文引用的UVTD文献为p.56 [57]，DOI `10.1109/JOE.2024.3503664`；本次没有取得能补齐颜色映射的官方说明。搜索未取得不等于官方从未发布，仍需用户提供对应资产说明或确认后的协议，不套用SUIM映射。

### 4.3 原Dataset/CE问题

- `data/unaligned_dataset.py:26–59` 只返回A/路径，不读mask，且len引用未定义B_size。`CycleGANModel.set_input:105–107`同样不设置label。不存在可用的Raw→semantic标签训练链。
- 独立 `unet_test/utils/dataloader.py:31–47` 假设VOC2007路径、Raw为.bmp而标签为.png，未做RGB解码；`:70,99`把标签粘贴到L模式容器，RGB输入会发生隐式灰度转换。仅改路径/后缀不能修复语义信息丢失。
- `png[png>=num_classes]=num_classes` 是源码的类别越界处理，不能当作官方编码转换或坏像素处理。RGB的0/255也不能直接当类ID。
- 此Dataset确实使用同一组resize、flip、粘贴位置处理图像/标签，图像BICUBIC、标签NEAREST（`:65–101`），**没有发现它把标签双线性resize**。但它还加入尺度/长宽比扰动、翻转、HSV变换和padding，不是已确认的本项目Stage3协议。
- `dataloader_medical.py:44–48` 是二值阈值逻辑，不可替代八色语义解码。两个Dataset的 `from utils.utils ...` 还依赖运行目录/包路径，不能直接认为从项目根可导入。
- `CE_Loss(inputs,target,num_classes=21)`（`unet_training.py:6–16`）将logits展平给CrossEntropyLoss，target须整数 `[B,H,W]`；不是RGB `[B,H,W,3]`、归一化mask或one-hot。候选8类logits要求有效ID在0..7。
- Dataset若配置8类，会把越界值设为8；旧 `CycleGANModel.backward:126` 只传两个参数，CE默认ignore_index却是21。因此值8会作为越界类别而非ignore处理。真实ignore是否应该存在、取何值仍待确定，不能为了运行静默clamp/过滤。
- CE对logits尺寸不符的判断是 `if h!=ht and w!=wt`；只差一个维度时不会对齐。固定256同步裁剪可在入口严格要求shape一致；若另行允许logits插值，需显式处理单维不符，绝不对离散标签双线性插值。

### 4.4 Stage 3配对预处理的待决合同

已知配对关系按用户确认采用，不再重做5380对完整性审计。但必须固定训练/验证/测试manifest和标签映射版本；检测XML的3380/2000分组不自动等同于本实验语义划分，SUIM TEST110张仍只作最终评价。

Stage1/2的D-11反射策略不自动完成Stage3的**图像+标签**处理授权。对39.bmp这类短图，必须决定是否图像/Mask同步reflect、或图像reflect而新增区域明确ignore；二者改变监督像素，不能自行二选一。之后只抽一次crop坐标同步应用，先保留RGB颜色或已解码整数，再得到Long mask。不能分别调用两次现有read_crop：它独立采样且会归一化输入，不返回共享裁剪坐标。

## 5. 完整 Tensor Shape 流程

以下为**静态推导**，B=2、RGB输入256×256、候选K=8；真实K须由标签合同最终确定。不是本次forward实测。

| 位置 | Tensor shape | 依据 |
|---|---|---|
| Xu / mask | `[2,3,256,256]` float32 [-1,1] / `[2,256,256]` long | 拟定配对输入合同 |
| E输出Fu1/2/3 | `[2,64,256,256]`、`[2,128,128,128]`、`[2,256,64,64]` | Vgg19_out切片/forward，`vggloss.py:34–55` |
| C输出Fc1/2/3 | 与对应Fu完全相同 | FE三独立尺度分支，`DenseNet.py:207–248` |
| LOW图像/内容入口 | 两侧均 `[2,64,256,256]` | DetailEnhancement |
| LOW的MEEM各组/concat/返回 | `[2,32,256,256]`×3→`[2,96,256,256]`→`[2,64,256,256]` | q=32，空间不缩小 |
| LOW输出Fe1（若启用） | `[2,64,256,256]`；旧活动入口直接Fc1 | LOW-on/off须记录 |
| MIDDLE.low图像/内容入口 | 两侧 `[2,128,128,128]` | Raw入口stride2 |
| MIDDLE.low的MEEM | `[2,64,128,128]`×3→`[2,192,128,128]`→`[2,128,128,128]` | q=64 |
| MIDDLE.high的三个SEM分支/权重 | 各 `[2,64,128,128]`；`[2,3,1,1]` | c=128,m=32 |
| HIGH2输出Fe2 | `[2,128,128,128]` | 两路0.5/0.5加法 |
| HIGH3的SEM分支/权重/Fe3 | 各 `[2,128,64,64]`；`[2,3,1,1]`；`[2,256,64,64]` | c=256,m=64 |
| G*入口 | `[Fe1,Fe2,Fe3]`列表，不先拼成单Tensor | `SAD.forward:330–336`，与Stage1一致 |
| SAD各入口投影及深层瓶颈 | 三路各64通道；深层64²→32²→16² | `DenseNet.py:254–286,337–348` |
| SAD上采样及skip融合 | 32²/64²/128²/256²，cat为128通道后压回64 | `DenseNet.py:351–369` |
| Xenh | `[2,3,256,256]`，Tanh [-1,1] | `DenseNet.py:323–325,375–376` |
| U-Net VGG16五级 | 64×256²、128×128²、256×64²、512×32²、512×16²（均带B=2） | `unet_test/nets/vgg.py:26–31` |
| U-Net四级解码 | 512×32²、256×64²、128×128²、64×256² | `unet.py:35–45,68–76` |
| logits / CE | `[2,K,256,256]` / scalar | final 1×1，不先softmax；target为Long ID |

不同尺度进入SAD后通过其既有层级skip融合，增强层本身没有额外三尺度concat。256满足SAD和任务VGG所需的多次2倍空间关系；奇数/非法尺寸应在未来入口拒绝或按明确协议处理，不临时引入resize补齐。

## 6. 梯度路径专项结论

### 6.1 应实现的完整反传图

```mermaid
flowchart RL
    CE[CE Loss] --> T[U-Net参数: 更新]
    T --> P[可微任务输入适配]
    P --> X[Xenh]
    X --> G[G*参数冻结: 保留输入导数]
    G --> F1[Fe1]
    G --> F2[Fe2]
    G --> F3[Fe3]
    F1 --> LOW[浅层DEM: 更新, 是否启用待决]
    F2 --> MD[中层DEM: 更新]
    F2 --> MS[中层SEM: 更新]
    F3 --> HS[深层SEM: 更新]
```

此图是**论文目标＋本次任务要求的拟实现计算图，不是现有Stage3运行结果**。本任务预期冻结E/C/G*、训练DEM/SEM/T；其中E/G的冻结可在Fig.2看到，C与T的完整训练开关没有被论文文字/公开闭环补齐，不能将本次预期全部写成论文逐项明确规定。

### 6.2 为什么冻结C/G不等于阻断增强模块

令Fc=C(E(Xu))，Fe=Hθ(Xu,Fc)，Xenh=G*(Fe)，L=CE(Tφ(P(Xenh)),Y)。冻结G*参数后，仍须计算G*关于Fe的Jacobian，因此 `dL/dθ = J_H^T J_G^T J_P^T J_T^T dL/dlogits`；冻结的是G*权重更新，不是其输入导数。

E/C处于增强模块之前，且按本任务固定，可在no_grad内只计算E→C。它们输出常量不妨碍之后DEM/SEM对自身参数建图；Raw图像分支的DEM卷积也必须在该no_grad上下文之外。G*前向、Fe、Xenh、T输入均不可detach/no_grad或转PIL/NumPy。未来不能复用BaseModel.test来做训练前向，因为它明确包裹no_grad。

### 6.3 现有代码的实际可判定范围

- `CycleGANModel.forward:112–121` 本身没有no_grad，也没有detach Fe/G输入；**未发现“作者将G前向错误包no_grad”的证据**。`BaseModel.test:98–106` 的no_grad用于推理，是合理行为，不能当作训练错误。
- E在 `Vgg19_out:44–46` 默认冻结；NC/FE、SAD没有在该旧包装里显式冻结。它们不在optimizer中不等于requires_grad=False；若补通T后仍沿用该方式，会计算未管理的梯度，optimizer.zero_grad也不会清除它们。
- LOW被optimizer列入但forward绕过，**若补通其他链并沿用LOW-off，CE不会给LOW参数梯度**。这是计算图结论，本次未运行并观测p.grad=None。
- HIGH2/HIGH3参与图像forward且被意图列入optimizer；UNET不存在、unet_out/label未赋值，导致当前旧入口没有可执行的CE图，不能报告其真实梯度为零/有限/非有限。
- Mynet调用LOW但没有CE/T/optimizer；仍不能提供任务驱动反传实验。

**验证分层**：当前能完成源码/静态图审查；Stage2的历史梯度测试不能覆盖Stage3；本次没有Stage3的实际backward、梯度范数、参数更新或Buffer不变实验。将来的Smoke必须测量，不得凭requires_grad或网络名字宣称通过。

## 7. 冻结、模式与 Optimizer 对照

| 模块 | 本次任务预期 | 作者活动旧包装 | 独立重建应满足的合同 |
|---|---|---|---|
| VGG E | 冻结 | 参数默认冻结；包装没有统一强制eval | requires_grad=False、eval、无grad、参数/buffers不变 |
| C / NC | 冻结 | FE默认可训练但不在optimizer | 加载Stage2['C']后冻结；可与E一起no_grad；不复用Stage2.train()的C更新逻辑 |
| G* / SAD | 冻结参数 | 默认可训练但不在optimizer | requires_grad=False、eval；forward必须建图传到Fe；不重初始化已加载权重 |
| LOW DEM | 训练，是否LOW-on须决策 | 被列入optimizer但未调用 | 若启用，必须在CE图中并获得有效梯度；若保留off，明确不训练它而非报称DEM完整训练 |
| HIGH2.low / DEM | 训练 | HIGH2内部调用，optimizer包含HIGH2 | 必须单独检查本分支梯度，不用HIGH2整体非零代替 |
| HIGH2.high / SEM | 训练 | HIGH2内部调用 | 同上，两个并行分支均检查 |
| HIGH3 / SEM | 训练 | 调用且列入optimizer | 有限梯度/更新 |
| U-Net T | 训练 | 仅model_names/optimizer引用，未实例化 | 明确初始化与输入桥接；只在已批准训练集联合更新；验证eval时不更新 |
| D / CLIP | 不参与本阶段CE | 旧包装额外加载CLIP但损失没使用 | 不加载到Stage3训练图/optimizer；来源信息可保存于元数据 |

未来optimizer参数对象集合应严格等于**实际启用的DEM/SEM加T**，数量也应一致以排除重复参数；所有E/C/G参数必须排除。不能仅检查模块名字是否在列表中。

当前E、FE、SAD、DEM/SEM所用GN或不跟踪统计的IN不等于BN；候选VGG16 U-Net卷积路径也没有BN/活动Dropout。仍应统一控制train/eval并比较state_dict；若改用resnet50等BN变体，running_mean/var/counter需另测，不能因参数冻结就认为Buffer自动冻结。

## 8. 论文、作者代码及当前工程差异表

| 项目 | 论文事实 | 作者源码事实 | 当前重建状态/建议 | 级别 |
|---|---|---|---|---|
| 浅层DEM | Fig.2/III.D包含浅层DEM | CycleGANModel LOW-off，Mynet LOW-on | 保留旧基线；新Stage3是否LOW-on需确认并记录forward分支 | P1 |
| HDE末层 | Fig.3标3×3 | EdgeEnhancer.out_conv为1×1 | 不自动改；3×3改变权重shape和数值，需独立决策/训练 | P1 |
| DEM池化 | 正文two downsampling，图AP未列stride | MEEM池化stride1；中层入口另stride2 | 不能把AP全改stride2；明确保留源码或另行重建 | P1 |
| 中层融合 | 中层同时用DEM/SEM | 并行0.5/0.5相加 | 可作为源码候选，系数不是论文明确值 | P1 |
| SEM残差/scale | Fig.4未画输入残差 | 最后+x，self.scale=1而非形参0.1 | 不删残差、不改scale；记录差异 | P1 |
| E/C/G冻结、T更新 | Fig.2/目标给出部分依据 | C/G未显式冻结；T未接入 | 按本次任务的阶段状态独立落实，勿冒充已有闭环 | P0 |
| U-Net类别/预训练 | 泛称U-Net，无这些精确配置 | 候选VGG16/8类；factory会覆盖预训练卷积 | K/权重/初始化顺序先确定 | P0/P1 |
| 标签/ignore | 只给式(15)语义mask | Dataset无RGB解码；8类ignore与CE默认21冲突 | 真实映射和CE合同先解决 | P0 |
| 图像/标签预处理 | 256 crop句直接描述第一阶段 | 主入口不crop且无mask；独立U-Net另有多种增强 | Stage3建立获确认的同步协议，不能照搬额外增强 | P0/P1 |
| 训练日程 | 50+50、Adam1e-4、batch2 | 默认40+40；调用时实际override未知 | 日程按论文；beta1=.5等列工程依据 | P1 |
| 恢复/记录 | 未给完整工程格式 | 旧入口只保存模块state_dict，latest可覆盖 | 独立epoch恢复、RNG、来源哈希和新run目录 | P0/P2 |

这些是待决/待重建内容，本次没有选择一种后暗称为作者原始训练实现。

## 9. Stage 1/2 接口兼容与 Stage 3 checkpoint

### 9.1 只消费正式来源，不修改它们

- Stage1格式由 `stage1.py:120–138` 定义：取训练包 `['G']`，加载原始SAD，strict=True；不能把整个训练包当state_dict。
- Stage2格式由 `stage2.py:215–240` 定义：`stage='stage2'`、mode、completed_epoch、global_step、`['C']`/`['D']`、optimizer/scheduler/rng/effective_config。Stage3只取 `['C']` 给FE strict=True，不需要加载D或Stage2优化器。
- FE分支参数名conv11/12/13与原netNC所用FE一致；SAD定义与当前Stage1相同。因此**结构/命名层面不需要权重转换**。这不等于本次已对服务器两个正式文件做strict-load或哈希验收。
- 正式接入时核对Stage2 mode=train、diagnostic_stage1=False、completed_epoch=200、配置100+100及用户验收记录。5380/2×200=538000仅说明用户给出的计数与该采样预算相符，不能替代文件验证。
- `train_stage2.py:271–289` 的effective_config包含来源G/VGG/CLIP哈希、Stage1元数据/验收、manifest与代码信息；Stage3需核对G/VGG与C训练来源一致。路径相同不能代替哈希相同。
- Vgg19_out已有显式weight_path/device分支（`models/vggloss.py:14–25`），可原样复用。VGG19 E与任务VGG16是不同组件，不共享同一权重文件。

### 9.2 原训练入口的保存/恢复不足

`train.py:43` 在每轮开始调用scheduler.step；`networks.py:56`线性公式分母为decay+1。默认40+40，不能声称作者正式跑了论文50+50。`save_epoch_freq=5`，每5轮保存epoch号及latest；`save_latest_freq=5380`按累计图像数另存latest，batch2不意味着每5380个batch保存（`train.py:49,66–75`）。没有独立结束日志证明该入口完成过正式Stage3。

`BaseModel.save_networks:144–160`只保存列入model_names的state_dict，并非optimizer/scheduler/RNG/global_step恢复包。continue_train只load_networks；没有精确epoch恢复。latest文件及 `BaseOptions.print_options:108–114` 的train_opt/test_opt会以写模式覆盖；参数记录还早于后续可能的覆盖，不应直接调用旧入口试跑。

### 9.3 建议的独立格式（未实现）

新run位于 `/data/czy/experiments/HSRUIE/stage3/<unique-run-id>/`，独占创建。Stage3包保存stage/mode/schema、实际forward开关（LOW等）、DEM/SEM/T的state、optimizer、scheduler、completed_epoch、global_step、Python/NumPy/Torch/CUDA RNG、有效配置/软件/源码差异、冻结E/C/G来源路径与哈希、任务backbone/任务初始权重哈希、标签表/ignore、split/manifest和预处理指纹。

保留原增强子模块参数名以便独立导出；不覆盖作者LOW/HIGH权重，不写回Stage1/2包，不将Stage3包交给Stage2.load_checkpoint。G/C只做strict消费；HDE若获准改3×3，不存在可宣称无损的旧1×1权重转换。每epoch保存唯一编号并支持完整边界恢复；新run恢复也记录原checkpoint SHA。

## 10. 问题清单与修复建议

| ID/级别 | 问题与证据 | 影响及正式实现前处置 |
|---|---|---|
| S3-P0-01 | 旧入口无netUNET实例化、unet_out、label；`cycle_gan_model.py:59,85–86,126` | 不能构成CE图；独立重建T和配对Dataset，不修补后冒称旧训练可复现 |
| S3-P0-02 | RGB语义未解码、真实类名/ID/ignore未确认 | 禁止转灰度、套SUIM表或静默clamp；获得官方依据/用户明确协议后固定映射及无效色检查 |
| S3-P0-03 | 候选8类、Dataset ignore=8、CE默认ignore=21；单维resize判断错误 | 明确K、ignore和Long target；shape一致/有效像素非空；不借双线性mask或假标签消错 |
| S3-P0-04 | C/G未冻结；LOW在optimizer却不forward；旧CE链缺失 | 新optimizer只含启用增强模块/T，冻结E/C/G且G保留输入图；逐分支验证梯度，不能仅看总loss |
| S3-P0-05 | 工厂UNET先加载VGG16后整体重新初始化 | 若选择预训练必须防止覆盖，并验证来源/hash/实际生效参数；否则明确记录从零初始化，不冒称pretrained |
| S3-P0-06 | Stage3 split、同步裁剪、短图mask边界未确定 | 决定监督数据合同后才允许真实训练；不要复用单图read_crop独立处理mask |
| S3-P1-01 | LOW-off vs Mynet/论文LOW-on | 用户确认新Stage3的forward；旧发布基线不变，输出和指标不可混称 |
| S3-P1-02 | HDE1×1、MEEM stride1、SEM残差/固定scale、中层0.5融合 | 明确哪些原样复用、哪些获准按论文重建；报告checkpoint兼容及对比边界，禁止顺手修结构 |
| S3-P1-03 | T的backbone、输入范围、任务预训练/随机初始化未定 | 推荐先以主unet.py作为结构候选；具体初始化/可微输入桥接需确认，不引入CLIP loss |
| S3-P1-04 | 作者默认40+40、epoch开头调度；无实际完整训练日志 | 新阶段按论文50+50，离散边界单独测试，beta/eps等标记源码/工程来源 |
| S3-P0-07 | 旧checkpoint只权重、配置日志/最新文件可覆盖 | 独立run与完整epoch恢复先实现；不触碰旧入口输出位置 |
| S3-P2-01 | 旧包装加载无用CLIP；loss_names含clip但无loss_clip | 新Stage3仅CE及必要组件；旧入口日志同样存在缺项，不作为可用基线训练 |
| S3-P2-02 | 重复mask构造/设备标量同步/数据拷贝可能有成本 | 仅提出后续数值对照及测量，见第11节；不宣称已有GPU提速结果 |
| S3-P2-03 | 较早文档状态和当前训练背景不同 | 本文明确时间与来源，不改写历史，也不以旧“未训练”否定用户已验收背景 |

## 11. 实现前决策与性能审查

### 必须先解决/由用户确认

1. **标签合同**：八色的官方类名/整数ID/背景/ignore；未知色策略；K及训练/验证/测试manifest。可以由用户提供已确认协议，不要求再次证明5380对文件名配对。
2. **结构合同**：新Stage3是否采用LOW-on；HDE保留1×1还是独立改3×3；MEEM池化、SEM残差及0.5融合是否原样复用。任何选择都保持旧test.py与作者权重不变。
3. **任务网络合同**：主Unet的backbone、初始化/预训练来源与哈希、任务输入适配。已给出的VGG19不解决任务VGG16来源。
4. **数据合同**：Stage3是否采用crop256、短图图像/Mask如何同步处理、是否存在ignore新增边界。D-11是现有工程参考，不自动补齐标签授权。

本任务已指定E/C/G冻结、DEM/SEM/T训练和CE，不需要把这份预期再当成无从决定的网络设计问题；但不能据此声称论文完整冻结清单已获作者训练代码确认。来源checkpoint真实性可在真实Smoke前做只读strict/hash核查，不必重新训练Stage1/2。

### 仅考虑不改数值/协议的候选（本次均未实施/测速）

| 候选 | 数值/RNG影响判断 | 将来必须证明的内容 |
|---|---|---|
| 仅E→C原图前缀no_grad、同batch只算一次 | 冻结输入前缀不需要图；不能扩展到DEM/G/T，也不能缓存跨随机crop的特征 | logits、CE、增强模块/T梯度、更新前后对照；冻结state不变 |
| 聚合finite标志和日志scalar后一次读CPU | 不改变原归约/检查，只减少同步；不减少检查次数语义 | 非有限/缺失梯度负例仍拒绝；loss与梯度一致 |
| 按h/w/device/dtype缓存相同FFT高通mask | 条件相同时mask不依赖样本，理论可复用；不改变公式、cutoff或complex精度 | mask逐位一致、HDE输出/输入与参数梯度一致，测量净收益 |
| pin_memory/non_blocking传输 | 意图只改传输，不能凭代码就保证吞吐提升 | 相同batch字节/顺序、设备结果对照和独立计时 |
| 增加worker/prefetch/persistent workers | 可能改变RNG、crop次序及恢复状态，不属于已证明无损优化 | 先固定正式采样/worker协议并验证恢复，不自动启用 |
| checkpoint写入整理 | 不降每epoch保存频率，不改变训练状态；异步写若没有一致快照会有风险 | 只保存已完成epoch、恢复等价、不可覆盖；未获验证不启用异步 |

不使用AMP/TF32/compile、多卡、改batch/分辨率/epoch或删loss来提速；不将“冻结G”误作可省去G反传。没有GPU计时，不能量化训练速度收益。

## 12. 建议的独立代码结构（未创建）

```text
data/stage3_dataset.py       # 明确RGB标签解码、同步padding/crop、split/无效像素门禁
stage3.py                    # E/C/G冻结；原增强模块；T和CE；optimizer/epoch恢复
train_stage3.py              # 显式data-check/smoke/train，来源验证、新run、完整记录
tests/test_stage3.py          # 标签/shape/CE/各增强分支梯度/冻结/更新/恢复
docs/stage3_implementation.md # 最终采用的决策、源码依据、假设和验收结果
```

优先复用原FE、SAD、Vgg19_out、FEM/DEM、主Unet及已测的epoch/RNG工具。不复制Stage2的CLIP/D/loss图，不直接改Stage1/2，不为了省事复用会改写旧日志的TrainOptions/TestOptions。以上为建议，不是本次实现交付。

## 13. Smoke 必须覆盖的项目（计划，未执行）

1. **数据/标签**：两张代表图及短图样例的同步crop；RGB/P/L按实际资产正确处理；八色可逆或明确映射验证，未知色拒绝；Long mask `[B,H,W]`，ID/ignore合法，有效像素不为零；不修改源文件。
2. **来源/结构**：正式Stage1 G、Stage2 C及VGG同源hash/strict加载；拒绝诊断/错阶段包；实际LOW/HDE/SEM配置记录。T预训练层在最终初始化后与指定权重一致。
3. **真实shape**：第5节所有主要接口；HIGH2两并行分支、RN50/D不加载；任务输出为logits而非unet_draw特征。非法尺寸和标签shape明确失败。
4. **CE**：手算或明确参考值，K/ignore一致，无softmax前置，NaN/Inf/全ignore拒绝；只差一边尺寸也不能漏检；标签无双线性插值。
5. **关键梯度**：仅CE backward，U-Net、浅层DEM（若启用）、HIGH2.low、HIGH2.high、HIGH3分别有有限有效梯度/更新；检查HDE空间/频率/attention和SEM多分支的连接，不能用整个HIGH2有梯度代替其两侧。
6. **冻结与反传**：E/C/G参数无grad、不更新、buffers不变；Fe、Xenh和T输入均保留图，确认CE穿过冻结G。用临时no_grad/detach负例证明测试会失败，而非只读requires_grad。
7. **optimizer/模式**：对象身份集合等于所有启用增强模块+T，数量无重复，冻结参数不在optimizer；train/eval后冻结状态持续正确；有BN变体时单测running buffers。
8. **恢复与安全**：真实单batch更新后独立smoke包恢复；完整epoch的optimizer/scheduler/RNG/下一轮shuffle与crop恢复等价；50/51/100边界最终轮非零更新；错配置/来源/阶段包拒绝，输出不覆盖，失败留诊断。

先做CPU合成合同，再在用户另行授权后执行RTX3090真实数据/权重单batch。单batchsmoke不冒充完整epoch或论文指标复现。

## 14. 最终训练验收条件与明确判断

**允许进入正式训练前**：第11节监督/结构/初始化/数据决定固定并有证据；Stage3实现完成；Stage1/2原有回归保留通过；第13节真实单batch前向、CE反向、所有预期模块更新、冻结状态、checkpoint恢复全部通过；记录设备/种子/软件/源码差异、全部权重哈希、实际forward、split/映射/预处理指纹及唯一run目录。论文日程为Adam1e-4、batch2、50+50共100epoch，精确离散LR、Adam其他参数和采样策略须标明工程来源。

**完成训练后**：核查mode=train、completed_epoch=100、最终包和结束状态、逐步loss有限、无静默跳图/标签、实际处理数量、optimizer/scheduler状态、来源指纹一致，并验证冻结模块未改变、可恢复/可独立重载。论文没有给出某个CE终值阈值，不能编造一个作为复现成功标准；训练技术完成也不等于论文指标复现。

评价必须沿用固定标签/ignore/后处理/任务模型协议和独立划分；若Stage1/2已见过全部5380 Raw，应如实说明预训练可见性，后续同图评价不能称完全未见。不得用SUIM TEST或计划中的测试集选择结构/早停。

**最终判断**：可以进入Stage3方案确认；不能在上述P0和P1关键选择未定时直接完成正式实现或启动训练。必须先解决的，是标签/CE合同、真实任务初始化、启用模块/冻结清单及配对数据协议；可留Smoke验证的，是已确定方案下的数值梯度、Buffer、真实权重strict加载、显存、参数更新和恢复。用户需要确认的是具体未定结构/监督/初始化选择，不是再次提供一套没有源码依据的新网络。本次没有实施任何这些建议。

## 附：本次实际检查记录

- 数据抽查计时：Asia/Shanghai `2026-11-15 12:36:56.279869+08:00` 至 `12:36:56.313976+08:00`；为带记录的四文件只读复核，不表示整份源码审计起止时间。源码审计开始绝对时刻未单独采集，未补造。
- 数据脚本环境：cwd `D:/Research/HSRUIE`；`D:/Miniconda3/envs/hsruie/python.exe -B -`，Python3.8.20、Pillow9.4.0、Windows10.0.26300；明确文件名选择，无RNG/随机seed、无GPU确定性设置。通过PowerShell内存脚本调用Pillow open/load/getcolors与标准库SHA-256，没有保存脚本、图片或日志文件。
- PDF环境：`D:/Miniconda3/python.exe -B -`，使用既有PyMuPDF；路径中文用Unicode转义，stdout显式UTF-8，避免Windows管道编码误读；渲染结果通过内存JPEG查看，无落盘。
- 只读命令范围：git status/branch/rev-parse/ls-files，rg枚举/查找，文件读取与哈希，公开作者固定源码读取；未调用会写参数文件或下载权重的入口。所有模型组件权重均未加载，阶段运行配置/Forward激活/实测梯度在本次均不适用。
- 本次没有运行Stage3单元测试或模型Smoke，不报告测试通过率、实测梯度范数或提速比例。已有Stage1/2测试结果只作历史证据。
- 结束核查目标：仅新增 `docs/stage3_audit.md`，开始时的122个文件均保持原SHA-256、HEAD/分支不变；无其他授权外文件产物。
