# RCR-06：固定棋盘格 Query 的二维更新恢复

[Issue #32](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/32)。**R1通过本轮两个视频的最小因果质量门，并在规定的PC完整MA+SMR配对中取得可辨的正净收益。** R1的soapbox/drift-straight J&F相对P1分别−0.60579/−0.07823 pp；R2的soapbox为−0.41540 pp。R2比R1高0.19039 pp，未达预登记的0.3 pp切换门，所以按规则仅R1进入第二视频与计时。完整MA+SMR相对同路径Q75平均节省6.44462%/6.62039%，每状态3/3轮正向。这是两固定F7状态、三个配对轮的PC证据，不是六视频、Val30、端到端或Mate 80验收；R2的第二视频和性能仍UNKNOWN。停止本轮，保留Q75候选，等待科研审核。

## 固定身份与实际完成

父成果 RCR-05 `45ff6e96763fa931acfff953462a0ffb4775c1de`，独立候选分支 `codex/rcr06-spatial-reconstruction`。任务原文UTF-8 SHA-256为 `1e68610aaeb68e425390f0da8306dd69c4e0fd8c246f81402d18ee50ed0ac3dc`，Issue身份及GACP读回见[任务来源](evidence/task-source.json)。它是人工任务原文哈希，不是正式GACP定义哈希。新候选全长前固定[协议](PROTOCOL.md)、[源文件身份](evidence/code-identity.json)及所有几何，不按A或视频结果调参。

复用RCR-01 `77b9211fe5e56f8df7f90bdbaccc9cc08d3bae15`原q_map、RCR-02 `7ec040c59785d986908e8a875473b65256e7f497`源码/逐帧评价/私有P1控制、CFA真实F7捕获、RCR-03 `b84e45fac247d0ebbd5c271454320e222c4a3612`完整MA replay和RCR-04 `5cc17bbae26ede2259d5deb620e86b113a910d73`保留Q75。RCR-05的一维F/D/I及此前全部FAIL原样保留，未重跑或改写。

权重SHA-256 `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`；原P1 CUDA FP32、RTX5070 Ti Laptop、PyTorch2.11.0+cu128、CUDA12.8、cuDNN91900、TF32关闭、原BF16 Memory存储、同一可选SAM2_C缺失回退。原vendor/helper/evaluator源码、JPEG/GT、首帧对象1提示逐字节身份匹配；旧P1 masks离线重评与冻结逐帧分数最大差0，没有重跑旧P1/Q50/Q75全长。[完整身份及旧成果索引](evidence/identity.json) · [冻结P1源码两树一致性](evidence/p1-source-integrity.json)。旧venv的解释器位置已失效，使用同CPython3.12.16运行时绑定现有site-packages，未重新安装或更换依赖。

| 项目 | 实际执行 | 结果 |
|---|---|---|
| A同状态诊断 | 两真实F7×四层，全部2048缺失位置×R0/R1/R2 | 49,152条原始行；直接读取历史完整U，新增Attention调用0 |
| 独立几何/合成场 | 坐标及旧inverse、常量/仿射/随机场、边界、代表逐字节保持 | 12项PASS |
| 新入口Q100 | soapbox F0–F7，8帧 | 直接字节及有序ID控制PASS |
| B soapbox | R1、R2各一次完整99帧 | 两者主质量与稳定性PASS |
| B drift-straight | 唯一选中R1，一次完整50帧 | PASS；R2按选择规则NOT_RUN |
| C完整MA+SMR | 两F7状态，ABBA/BAAB/ABBA，共24正式槽位 | 正净收益；CPU Q100及形状控制PASS |

共新增256个因果视频帧（8+99+99+50），候选正式干预908个帧×层调用；没有增加其他视频、采样参数、层组合、重复计时或设备实验。

## 采样、恢复与真实执行路径

64×64网格中，每个2×2按A=(0,0)、B=(0,1)、C=(1,0)、D=(1,1)。2048代表严格按原RCR-01 **cell-major A,D** 顺序，不改成全局升序；逐项核对旧keep和旧inverse完全相同。固定R0的B/C均复制A，未把旧对照改成最近邻。[完整索引、邻居与权重](evidence/index-contract.json) · [恢复源码](reconstruction.py)

| 路径 | Q/K/V输入投影与RoPE | Self SDPA | 输出投影 | 恢复 |
|---|---|---|---|---|
| 旧Q50/R0 | 全4096行、原坐标 | 2048×4096 | 2048行一次 | B/C取U_A |
| R1 | 同上 | 同上，所有代表一次矩形Attention | 同上 | 每块一次(U_A+U_D)/2，B/C复用 |
| R2 | 同上 | 同上 | 同上 | 缺失位置真实上下左右代表求和，除实际邻居数 |
| Q75参考 | 原4096行投影、原坐标 | 3072×4096 | 3072行一次 | 冻结原Q75恢复 |

所有4096位置最后执行自身原X_i+恢复U_i；A/D更新直接拷贝、逐字节保持，不插值原X。Cross/S64/SMR/FFN/Memory/FIFO保留原算法，各臂从F0独立演化，未来GT只评分。R2所有缺失位置共1922个四邻居内部点、124个三邻居边缘点、2个二邻居角点；没有跨边环绕或读取缺失值，也不补零后仍除4。实现使用固定稠密小索引表、Gather、有效位mask、求和/实际计数、index_copy；未构造4096×2048恢复矩阵，未开发Kernel。

初次合成常量严格比较暴露FP32预乘1/3使常量7出现约4.8e−7舍入差，已保留该开发失败；正式推理前改为有效邻居求和后除实际计数，数学方法与几何未变，最终控制通过。另有一次任务元数据读取受GBK默认编码影响，在实验前停止并固定UTF-8。[开发失败记录](evidence/development-controls.json) · [独立坐标/合成场控制](evidence/geometry-controls.json)。这些开发控制不改写任何历史科研FAIL。

## A：恢复误差尾部与空间机制

完整U来自原RCR-02 P1 `control.npz` 的四个self_l键，逐文件SHA匹配；读取原捕获curr/pos和Cross输出，用原FFN恢复串行状态。两个MA终点与原捕获最大差均1.90735e−6，满足atol=rtol=1e−4。无新Self/Cross Attention运行，不为每个恢复方案重复参考计算。原始U不公开上传。局部估计从同一个完整U取代表，隔离恢复几何；它不测试矩形SDPA的数值微差，也不冻结B中候选后续状态。[控制、来源及全分区统计](evidence/mechanism.json)

主要指标 e_X=||U_hat_i−U_i||₂/max(||X_i||₂,1e−8)，只对2048个缺失位置统计。下表单位为百分比，三元组均为R0 / R1 / R2；Mean/P50/P95/P99/max、相对U范数误差及保留/全网格/真实边缘/离线GT各分区完整结果见JSON和[复算表](evidence/mechanism-overview.csv)。保留位置误差0，没有混入主均值稀释它。

| 状态·层 | 缺失Mean% | 缺失P99% | 缺失max% |
|---|---|---|---|
| soapbox L0 | 1.584 / 1.338 / 1.034 | 9.863 / 6.340 / 4.111 | 13.675 / 11.443 / 7.517 |
| soapbox L1 | 4.656 / 3.859 / 3.207 | 17.683 / 14.150 / 12.031 | 27.599 / 21.483 / 15.646 |
| soapbox L2 | 4.630 / 3.780 / 2.623 | 24.611 / 18.792 / 13.003 | 40.617 / 42.439 / 33.316 |
| soapbox L3 | 2.779 / 2.193 / 1.379 | 17.699 / 13.146 / 8.478 | 34.752 / 29.686 / 17.039 |
| drift-straight L0 | 1.783 / 1.491 / 1.174 | 12.211 / 7.670 / 5.321 | 21.296 / 11.809 / 11.542 |
| drift-straight L1 | 4.627 / 3.680 / 3.222 | 14.817 / 11.554 / 9.913 | 27.032 / 20.019 / 18.515 |
| drift-straight L2 | 4.702 / 3.697 / 2.763 | 21.357 / 17.469 / 11.818 | 81.554 / 62.934 / 28.531 |
| drift-straight L3 | 2.925 / 2.252 / 1.489 | 15.171 / 11.803 / 7.605 | 40.035 / 29.780 / 14.935 |

R1和R2均在8/8状态层降低平均值与P99，R2均低于R1；这不是逐点支配。R1有28.32%–34.03%的缺失位置比R0更差，R2也有15.14%–29.15%更差。soapbox L2的R1最大误差42.439%反而超过R0的40.617%。具体反例：soapbox L0 (row62,col5)，R0为0.2103%，R1升至6.9665%，位置是背景且非真实边缘。80个最强恶化实例和R2对R1逐点恶化比例均公开，不能只看较低均值。[反例](evidence/mechanism-counterexamples.json) · [各臂最差位置](evidence/mechanism-worst-positions.json) · [逐缺失点原始误差](evidence/mechanism-rows.csv.gz)

空间并非均匀平滑。R2在L0仍有真实边缘尾部：soapbox边缘P99为6.425%，内部3.113%；drift分别10.149%/3.346%。L2的困难点则常在内部或目标轮廓：R2的soapbox/drift GT边界P99为25.885%/27.336%，高于目标内部15.680%/9.663%；但L0的背景P99又高于目标边界，不能说误差只发生在物体边界。GT标签完全离线沿用CFA00：nearest缩至64×64，3×3膨胀/腐蚀，void排除；不是原像素精细边界或在线选择依据。每状态层的尾部位置不是独立视频样本。

![soapbox固定F7空间误差](evidence/mechanism-map-soapbox.svg)

![drift-straight固定F7空间误差](evidence/mechanism-map-drift-straight.svg)

图中每层三种方法使用同一0至实际最大值色标，不裁剪尾部，保留点灰色。上左角为(row0,col0)，蓝→青→黄→红表示误差增大。[图表与标量复算源码](summarize_mechanism.py)

数学上，R1把两个不同空间点B/C赋同一更新，非双线性插值。若U(r,c)=a·r+b·c+d，R1在B/C的误差分别为(a−b)/2与(b−a)/2，即使局部仿射也不保证精确。R2内部点的四个真实代表对称，线性项相消；定义L(U)=U_up+U_down+U_left+U_right−4U_center，则 **U_hat−U=L(U)/4**。这是代数恒等式，数值控制通过，不把它当成独立相关性发现。真实边界缺少对称邻点，仿射精确性不成立；真实更新场曲率、非线性变化和尾部仍存在。相对U范数与相对X范数均报告，较小的残差比例并不意味着更新本身准确，例如R2 soapbox L1相对U误差P99约52.30%。

## B：完整因果视频主验收

新Q100确实经过新restore入口（4096行index_copy路径），soapbox F0–F7的Self四层/logits/Memory均与原P1直接字节相同、max_abs=0，Mask、条件Memory、有序S64/SMR及PC消费索引重建相同，成熟CUDA efficient SDPA分派一致。[控制](evidence/controls.json)。独立合成测试覆盖R1均值和R2邻域算术；Q100不冒充对近似恢复本身的数值等价证明。

三个候选完整运行的908个干预帧×层均记录Q=2048、K/V=4096、一次SDPA与一次2048行输出投影、4096行有限Self输出；原P1 runner检查逐帧logits有限，F0–F6 logits/Memory哈希、Mask、有序ID与P1一致。Q100还直接检查8帧完整Memory有限。正式长视频未另存每帧完整Memory数值以便独立逐元素复验，保留原Memory哈希和真实反馈，不把哈希当作所有Memory元素有限性的单独证明。所有后续状态均由当前候选输出产生。[因果runner](run_quality.py) · [原始逐帧评分、形状与有序选择](evidence/quality/)

主J&F排除首尾帧；soapbox主区间F1–F97、干预区间F7–F98，drift主区间F1–F48、干预区间F7–F49。单位为分数/百分点。

| 视频 | 臂 | J | F | J&F | 相对P1 Δpp | 相对旧Q50改善pp | 门 |
|---|---|---:|---:|---:|---:|---:|---|
| soapbox | R1 | 90.666242 | 94.908527 | 92.787384 | -0.605790 | +1.251221 | PASS |
| soapbox | R2 | 91.212954 | 94.742594 | 92.977774 | -0.415400 | +1.441611 | PASS |
| soapbox | q50（复用） | 89.695868 | 93.376459 | 91.536163 | -1.857011 | — | 历史 |
| soapbox | q75（复用） | 91.042299 | 94.883701 | 92.963000 | -0.430174 | — | 历史 |
| drift-straight | R1 | 96.437664 | 98.068904 | 97.253284 | -0.078228 | +0.431976 | PASS |
| drift-straight | q50（复用） | 95.942062 | 97.700554 | 96.821308 | -0.510204 | — | 历史 |
| drift-straight | q75（复用） | 96.239296 | 98.022232 | 97.130764 | -0.200749 | — | 历史 |

| 视频·臂 | F7–末帧J&F / Δpp | 最差帧 / Δpp | 新空mask连续 | ≥10pp严重下降连续 |
|---|---|---|---:|---:|
| soapbox R1 | 92.836052 / -0.640953 | F29 / -2.188063 | 0 | 0 |
| soapbox R2 | 93.028415 / -0.448590 | F40 / -3.668032 | 0 | 0 |
| drift-straight R1 | 97.196180 / -0.118195 | F49 / -1.327448 | 0 | 0 |

两种soapbox恢复都显著缩小本次观测的旧Q50损失，但“改善pp”是同契约点估计差，不是重复随机试验的显著性结论。R2虽平均质量略高，最差帧下降3.668pp反而比R1的2.188pp大；没有用均值掩盖反例。R1两个视频的平均Δ为−0.34201pp，仍有实际精度损失，并非与P1严格等价。只满足冻结≤1pp最小门，未验证六视频或全Val。R2未做第二视频并非质量FAIL，而是预设唯一候选规则；其完整可行性UNKNOWN。[soapbox判定](evidence/stage-B-soapbox.json) · [独立确认](evidence/stage-B-drift-straight.json)

所有近似臂从F7改变SMR有序排名，消费索引从F8出现差异，S64也在F8/F9变化。soapbox R1/R2各368/368次SMR排名不同、361次PC消费顺序不同；R1 drift为172/172和166次。质量通过不意味着因果状态不变。PC FIFO字段只是从实际消费布尔mask按源顺序重建，不是独立原生Gather追踪，不能作为端侧生命周期契约已验收的证据。

## C：相对Q75的完整MA净收益

只在R1两视频质量通过后执行。复用原RCR-03 `once` 与 `timed` 函数和CFA串行Replay：CPU FP32、4 intra-op/1 inter-op、原Self SDPA、Cross dense/shared recent-logits、S64、FFN、完整四层自身串行更新及每层真实SMR Top204反馈。每臂自己的上游输出进入后续层，不固定参考层输出；固定F7 Bank/history输入同臂公平。静态索引表与原Q75映射允许预生成，Hook安装/模式切换和预热不计时；每次计时包括实际Query Gather、代表投影、R1均值/缺失位置Gather/完整布局恢复和其内存分配。原完整4096行输入Q/K/V投影没有减少；SMR复用Cross已有logits，不再算一次QK。这里没有Vulkan/手机/native推理或跨视频FIFO调度。[实现](performance.py) · [输入及实际计时代码SHA](evidence/ma-inputs.json)

CPU两臂均分派成熟 `aten::_scaled_dot_product_flash_attention_for_cpu`，每层同一矩形Self调用。新CPU Q100入口与同平台原完整MA逐位一致，有序S64/SMR一致；对旧CUDA捕获最大偏差soapbox9.77516e−6、drift9.38773e−6，容差PASS而非跨平台逐位PASS。候选/Q75控制均检查完整Self/Cross/recent有限、实际Q/K/V与投影形状。[CPU控制](evidence/ma-controls.json)

A=同路径冻结Q75，B=R1。每状态正式6个A+6个B，三轮ABBA/BAAB/ABBA，总24槽位；无删点、试到正向或与历史时间相减。表中总时间含MA与SMR反馈，单位ms。

| 状态 | Q75 Mean / P50 / min–max | R1 Mean / P50 / min–max | Mean节省 | 节省率 | 正向轮 |
|---|---|---|---:|---:|---:|
| soapbox | 657.932 / 656.335 / 640.279–680.971 | 615.531 / 614.853 / 601.517–630.944 | 42.401 | 6.44462% | 3/3 |
| drift-straight | 655.742 / 656.206 / 645.626–664.230 | 612.330 / 610.918 / 597.074–627.615 | 43.413 | 6.62039% | 3/3 |

| 状态 | MA均值 Q75→R1 | SMR反馈均值 Q75→R1 | 三轮总时间差 A−B |
|---|---|---|---|
| soapbox | 619.752→578.599 | 38.180→36.932 | +32.487 / +65.978 / +28.739 |
| drift-straight | 619.304→574.995 | 36.438→37.335 | +42.367 / +50.500 / +37.371 |

[24槽位原始CSV](evidence/timing.csv) · [配对均值、逐轮差与范围](evidence/timing-summary.json)。每状态三个配对轮均正向，原始A/B范围也分离，约42–43ms净收益在本次小样本中可辨；但soapbox逐轮差28.739–65.978ms，波动明显。drift的SMR反馈反而增加约0.896ms，已保留；不能把总收益全归因于某个算子或声称Cross/SMR也普遍减少。没有单独恢复算子计时或微架构因果分解，没有依据均值计算新的break-even实验，也不把三轮当作总体稳定性的充分证明。

理论上Self QK/PV从Q75的51.53961降为34.35974 GFLOPs/四层，减少1/3；代表输出投影从1.61061降为1.07374 GFLOPs。输入Q/K/V投影不变，Cross/S64/FFN/SMR仍在；R1每块256维均值并恢复2048缺失行有真实成本，R2四邻域Gather成本更高但本轮未计时。理论算量、成熟Kernel分派、完整MA观测分开报告；不把1/3写成MA加速，不从PC推导Mate80或端到端收益。

## 复现、未知与交付边界

已有资产准备与环境身份见父RCR-02/05复现说明；模型/数据/原始预测大Tensor不在公开仓库。以下命令使用外部已核验工作区/数据集、同版本依赖，运行时设置UTF-8。`$here`是本目录，`$evidence`是新的空输出目录，`$private`是新的私有输出目录；禁止对本次已有输出直接再执行因果或计时。

```powershell
$env:PYTHONUTF8='1'
& $python "$here/../rcr05/audit_inputs.py" --workspace $workspace --historical-private $historical --dataset $dataset --out $evidence
& $python "$here/verify_geometry.py" --workspace $workspace --out $evidence
& $python "$here/mechanism.py" --workspace $workspace --historical-private $historical --kvr01 $kvr01 --kvr011 $kvr011 --gt $gt --out $evidence
& $python "$here/summarize_mechanism.py" --out $evidence
$common=@('--workspace',$workspace,'--dataset',$dataset,'--private',$private,'--public',"$evidence/quality",'--historical-private',$historical)
& $python "$here/run_quality.py" @common --mode q100 --movie soapbox
& $python "$here/summarize_quality.py" --out $evidence --control --private $private --historical-private $historical
# 只有控制PASS后各执行一次，必须两者都完成。
& $python "$here/run_quality.py" @common --mode R1 --movie soapbox
& $python "$here/run_quality.py" @common --mode R2 --movie soapbox
& $python "$here/summarize_quality.py" --out $evidence --movie soapbox
# 按stage-B-soapbox.json选择唯一winner；只有有通过者才能继续。
& $python "$here/run_quality.py" @common --mode $winner --movie drift-straight
& $python "$here/summarize_quality.py" --out $evidence --movie drift-straight
# 只有stage-B-drift-straight.json next=C，才执行24正式槽位。
& $python "$here/performance.py" --workspace $workspace --kvr01 $kvr01 --kvr011 $kvr011 --out $evidence
```

已证实：固定旧Q50采样下，仅改变恢复可在本次两视频门内工作；R1有真实PC完整MA+SMR增量收益。A的平均/尾部改善与B的通过同时出现，不证明单一误差指标导致质量改善，也未证明R1/R2优于所有50%方法。真实边缘/内部反例与因果ID变化保留。

未知：六视频/Val30、其他对象/时刻/遮挡、R2独立确认与性能、Mate80及E2E，均未授权扩大且未实施。保留每帧Self/logit有限检查和必要Memory控制；未以哈希替代长视频全Memory元素重检。Q75候选、冻结P1、既有报告和主工作区科研代码未修改，没有训练、Kernel、手机、合并、任务状态推进。

GACP仓库ID1470223827；实际bootstrap成功，固定协议 `7cb657f255f51423e608fca3f0fa49d08f4b9202`，recover的source_integrity verified、partial true、stale false、errors空；source_trust仍not_independently_verified，executable false。Issue32是人工Issue，不伪造正式UUID/Approval/Claim/Result。按用户直接授权普通成果归档，完整原字节清单见[MANIFEST](evidence/MANIFEST.json)；发布后的网络/回读状态在Issue普通回执单列，不把CLI可用性等同于正式信任建立。

结论：**R1最小可行性PASS；R2 soapbox PASS、后续UNKNOWN。** 本轮完成后暂停。是否扩展验证或改变候选由科研审核决定，不替换已有Q75。
