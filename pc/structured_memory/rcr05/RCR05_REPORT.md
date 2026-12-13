# RCR-05：中心—边缘代表 Query 的最小可行性验证

[Issue #31](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/31)。本轮 **soapbox 因果质量 FAIL，按协议停止**。固定中心—边缘 F、依赖代理 D、唯一插值追加 I 的主 J&F 分别下降 **3.60334、2.17245、1.89940 pp**，均超过1 pp门，也都未优于预算匹配的旧Q50（−1.857 pp）。没有候选进入 drift-straight 全长确认，完整MA性能阶段未触发。不把 NOT_RUN 写为性能失败或零收益，不修改Q75。

## 来源、身份及实际完成范围

固定依据：CFA-01 `d1a5e210bd2e3e9a5385e52eed0dac78c510745e`、CFA-02.1 `4af867abb440cb72a2cfca6596fe6b83d20edc10`、RCR-02 `7ec040c59785d986908e8a875473b65256e7f497`、RCR-03 `b84e45fac247d0ebbd5c271454320e222c4a3612`、RCR-04 `5cc17bbae26ede2259d5deb620e86b113a910d73`。独立分支从RCR-04固定成果建立；已有报告、PASS/FAIL及Q75候选保持不变。

已独立阅读固定CFA-01及修正后的CFA-02.1。后者先修复了重复Output Projection，再得到72项严格容差检查通过、216/216个MA配对慢于Dense的负结果；不能引用旧实现缺陷当作算法结论。本轮只分组选代表、统一一次Attention，不重做分组K/V Gather、多SDPA或规划性能研究。[固定参考报告身份](evidence/reference-sources.json)

任务原文UTF-8 SHA、人工Issue身份与时间见[任务来源](evidence/task-source.json)，它不是正式GACP定义哈希。[预登记](PROTOCOL.md)在新候选全长执行前固定抽样与分支门，没有按A或soapbox表现改几何。

P1 CUDA FP32、RTX 5070 Ti Laptop、PyTorch2.11.0+cu128、CUDA12.8、cuDNN91900、禁用TF32，沿用原BF16 Memory存储和缺失可选CUDA扩展时的原回退。权重SHA=`7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`。vendor/原helper/评价源码、两视频JPEG和GT、已派生首帧对象1提示均匹配RCR-02原字节。私有P1 Mask重新按现有GT离线核对，逐帧指标与冻结公开记录最大差为0；只核验已有预测，没有重新运行基线。P1/Q50/Q75各自旧评价、顺序记录由固定commit及文件SHA索引直接复用，未混入Mate 80数值。[身份及旧基线索引](evidence/identity.json) · [两实际源码树与捕获源哈希](evidence/p1-source-integrity.json)

| 阶段 | 实际完成 | 结果 |
|---|---|---|
| A机制 | soapbox、drift-straight真实F7，L0–L3 | 来源与状态控制PASS；局部误差仅诊断 |
| 新包装Q100 | soapbox独立F0–F7，共8帧 | PASS |
| B第一视频 | F、D各一次完整99帧；两者失败后I一次完整99帧 | 三者主质量FAIL，稳定性门PASS |
| B第二视频 | drift-straight全长 | NOT_RUN：无soapbox通过者 |
| C完整MA配对 | 原定两状态24槽位 | NOT_RUN：B先决门未过 |

共新增305个因果视频帧（8+3×99）。没有运行旧Q50/Q75或P1全长，没有手机、训练、新Kernel、方向/组长/距离/层组合搜索。[完成矩阵](evidence/execution-matrix.json)

## 实际几何、执行路径与控制

64×64真实网格。F每行前60位置为10个长度6的组，各取0、2、5；尾4取0、3，共32代表/行、2048代表/图。最近恢复平手取小空间索引，禁止跨组/跨空间行。一个6组的恢复索引是 `[0,0,1,1,2,2]`（指三代表在组内的槽位）。

D每行5个长度12宏块，只在5、6、7之后切分。使用本帧本层**实际post-RoPE Q**相邻两向量平方L2最大的切缝，平手6+6、5+7、7+5；两段各取首、floor((g−1)/2)、尾。典型宏块锚点：5+7→`0,2,4,5,8,11`；6+6→`0,2,5,6,8,11`；7+5→`0,3,6,7,9,11`。尾4同F。所有D切分以批量Tensor计算，无完整QK、排序、聚类或未来信息。

I的分组和2048锚点与F完全相同，只把最近复制改为组内相邻锚点线性插值。六组中位置1取前两锚点各1/2，位置3/4取中、尾的2/3:1/3和1/3:2/3；尾4中位置1/2按1/3、2/3插值。代表自身更新保持不变，权重和为1。

| 操作 | 本轮F/D/I契约 |
|---|---|
| 输入Q/K/V投影与完整坐标RoPE | 保留原4096行 |
| Self SDPA | 每层一次，Q=1×1×2048×256，K/V各1×1×4096×256 |
| 输出投影 | 每层一次，仅2048代表行 |
| 恢复输出 | 4096位置的投影后更新 |
| residual | 每位置自己的原X_i，原vendor层执行X_i+恢复更新 |
| Cross/S64/SMR/FFN/Memory/FIFO | 原算法，各候选自己的状态 |

只通过原Self SDPA与out_proj hook介入，未改已验证Q75及冻结推理源码。三段正式视频全部F7起干预，1104个帧×层调用均核验一次SDPA/一次投影及真实2048×4096形状；各自F0–F6 Mask/logits/Memory及可用有序ID与旧P1一致。S64/SMR和FIFO后续变化只诊断，不把离散变化误判成局部正确性失败。[实现](representatives.py) · [原runner扩展](run_quality.py) · [逐帧形状及实际组](evidence/quality/)

短Q100实际调用新规划/恢复包装，四层Self更新、F0–F7 logits和Memory最大差均为0，六项大数组直接字节比较也全部相同；Mask、条件Memory、实际SDPA dispatch、有序S64/SMR/FIFO均一致。运行使用同一个成熟CUDA efficient SDPA分派。独立逐组Python参考另核对实际D F7四层锚点、5/6/7与混合切分、平手及I恢复/代表自身保持，12项通过；没有借此修改候选。[Q100控制](evidence/controls.json) · [独立几何审查](evidence/geometry-audit.json) · [审查源码](verify_geometry.py)

## A：真实依赖与更新误差

预先选行0、21、42、63；每行宏块起点0、24、48及60..63尾组，共12个12位置宏块+4尾组、160行/层。八个状态×层共有1280条真实全K概率行，对F/D/I产生3840条恢复诊断，切缝记录288条。样本是固定空间分布、含尾部的诊断样本，不是全网格均匀随机样本，统计不外推为所有Query分布。

已有捕获缺少完整逐层Self Q/K/V；只为恢复原P1下一层状态，每层执行一次成熟全Self，复用捕获的Cross输出和原FFN，不重算完整Cross Attention。显式概率只计算160条抽样Q对4096完整K。恢复后的末层MA与原捕获最大差分别为soapbox1.43e−6、drift-straight1.91e−6，均通过1e−4门。F/D/I的局部诊断从同一全Self投影更新中提取代表，避免再运行逐组或逐候选Attention；这是数学恢复诊断，不宣称不同矩形shape的Kernel逐位相同。F/D/I的局部诊断在**相同原P1状态**上比较；这里的参考Cross复用不用于B独立视频，不是C性能数据。[机制源码](mechanism.py) · [原始概率距离与误差](evidence/mechanism-rows.csv) · [切缝记录](evidence/mechanism-seams.csv) · [组内距离/锚点](evidence/mechanism-groups.csv)

真实概率距离为TV=1/2Σ_k|P_i(k)−P_rep(k)|，覆盖完整K轴；同时记录组内两两TV、切缝两侧TV，以及投影后更新误差||U_i−U_hat_i||/||X_i||和相对||U_i||的误差（分母最小钳位1e−8）。没有把TopK重合或行余弦当作依赖相同。

| 原P1状态/层 | Q距离与切缝TV Pearson | 最大TV切缝命中 | 平均更新误差/原residual F / D / I |
|---|---:|---:|---|
| soapbox / L0 | 0.806 | 83.3% | 0.948% / 0.953% / 0.716% |
| soapbox / L1 | 0.929 | 75.0% | 2.113% / 1.969% / 1.635% |
| soapbox / L2 | 0.933 | 91.7% | 1.959% / 1.983% / 1.325% |
| soapbox / L3 | 0.871 | 75.0% | 1.241% / 1.243% / 0.833% |
| drift-straight / L0 | 0.860 | 83.3% | 1.277% / 1.197% / 0.992% |
| drift-straight / L1 | 0.938 | 58.3% | 1.879% / 1.869% / 1.599% |
| drift-straight / L2 | 0.858 | 83.3% | 2.220% / 2.047% / 1.591% |
| drift-straight / L3 | 0.857 | 58.3% | 1.384% / 1.386% / 0.862% |

D在8/8个状态×层降低了抽样平均TV，但仅4/8降低了平均更新/residual误差；其余4个有小幅反向。切缝最大TV命中73/96=76.04%，不是严格等价代理。I在8/8降低平均局部更新误差，跨状态层等权均值由F的1.6276%降到1.1942%，D为1.5809%；仍不能据此预测视频门通过。A未设置局部硬阈值，也未据此改变候选。[完整分位统计及局限](evidence/mechanism.json)

1280个相同位置对照中，D出现10个“TV降低但投影更新/residual误差反而增大”的位置；I虽在全部状态层均值上更好，仍有177个位置比F更差。空间尾4组的F/D逐值完全相同，符合尾组不变契约；尾组平均更新/residual误差F/D为1.8698%，I为1.2940%。P95与max极端误差逐状态层保留，不能以均值替代。[具体反例](evidence/mechanism-counterexamples.json)

**数学解释（不冒充已测因果原因）。** P(q)=softmax(qK^T/√d)的局部KL二阶项为 δq^T Cov_P(K) δq/(2d)。欧氏Q距离省略了Key及当前概率加权协方差的方向性，因此只是代理，不是实际依赖距离。对投影后更新U_i=(P_iV)W_o^T+b，复制误差为((P_i−P_r)V)W_o^T；TV更小不保证该向量误差更小。可有上界||ΔU||₂≤2TV·max_k||v_k||₂·||W_o||₂，但本轮没有估计这些上界常数，也没有由它推导分割质量保证。

当插值权重和为1时，Σw_rU_r=(Σw_rP_r)VW_o^T+b，解释了为何必须在投影后更新上恢复、保留原X_i；它并不使Σw_rP_r等于真实P_i。S64/SMR等离散选择及多层多帧反馈可能改变扰动演化，本轮只观察到变化时序，未隔离各分支的独立质量贡献。

## B：完整因果质量及反例

主J/F/J&F按对象1、F1–F97计算，GT后续帧只用于推理后评分。全部候选从真实首帧独立建立Memory，无逐帧参考注入。下表复用旧P1/Q50/Q75同契约分数，并列新50%预算候选。

| soapbox方案 | 实际Q | J | F | J&F | 相对P1 pp | 门 |
|---|---:|---:|---:|---:|---:|---|
| P1（复用） | 4096 | 91.586427 | 95.199922 | 93.393174 | 0 | 基线 |
| Q50（复用） | 2048 | 89.695868 | 93.376459 | 91.536163 | -1.857011 | FAIL |
| Q75（复用） | 3072 | 91.042299 | 94.883701 | 92.963000 | -0.430174 | PASS |
| F | 2048 | 88.752611 | 90.827055 | 89.789833 | -3.603341 | FAIL |
| D | 2048 | 89.664047 | 92.777399 | 91.220723 | -2.172451 | FAIL |
| I | 2048 | 90.372009 | 92.615546 | 91.493777 | -1.899397 | FAIL |


| 新候选 | F7–末帧差 pp | 最差帧/差 pp | 新增空Mask最长 | ≥10pp退化最长 |
|---|---:|---|---:|---:|
| F | -3.842310 | F61 / -10.157052 | 0 | 1 |
| D | -2.331393 | F61 / -9.587943 | 0 | 0 |
| I | -2.028781 | F52 / -5.115765 | 0 | 0 |

三者均无GT非空时的空Mask。F有单帧超过10 pp退化，但未持续5帧；三者都通过稳定性子门，失败原因是主J&F超过1 pp损失。D相对F提高1.43089 pp，I相对F提高1.70394 pp，但仍未解决旧Q50质量退化。I甚至比旧Q50主J&F低约0.0422 pp，不能称为超过旧方法。

三个候选均在F7首先出现Mask与SMR排名变化，实际FIFO Gather顺序变化从F8出现；F/D/I的SMR排名各368/368次变化。实际消费的FIFO顺序变化为363/362/363次。状态差异不能仅以ID变化频率推断质量；它们也不表明恢复算法严格等价。[全部逐帧质量差](evidence/quality-differences.csv) · [门与原始选择差异](evidence/stage-B-soapbox.json)

按规则，F/D失败后只运行I；I仍失败，没有任何候选去drift-straight全长确认。该视频仅A阶段F7机制诊断，不得把它写成新候选因果质量PASS或FAIL。没有层/方向/组长/距离试错，没有额外补充视频。

## 计算成本、性能边界与停止决定

F/I规划固定，可预生成；D每层320个宏块×3个候选切缝×256维，共245760个通道平方差，另有归约、argmax和小型索引构建。一次Q向量差张量约0.94 MiB（逻辑大小，不是实测峰值），不存在4096×2048选择矩阵。D规划在每帧每层由当前Q重算，不缓存数据依赖结果；全部代表一次Gather和一次规则矩形SDPA。

最近恢复需要一次全位置代表更新Gather。I需要左右两份全位置Gather及逐元素lerp，不能把插值当作免费操作。输入Q/K/V投影保持全量，未减少K/V Projection；只减少Self QK/PV及代表输出投影。2048相对3072代表的Self QK/PV理论算术减量为1/3，不是完整MA、E2E或端侧加速比。

由于B主门失败，**C未运行**，本轮没有新的完整MA、单层、CPU配对、E2E或手机延迟结论。未拿RCR-03/RCR-04历史耗时相减，也未以诊断/profiler时间代替性能。不能确认实际代理/插值开销是否会抵消收益；保留UNKNOWN，遵守停止条件。

结论只否定本轮冻结的三个最小实现在soapbox的质量可行性，不等于证明所有50%代表方法都不可能。Q75保持原已验证候选地位；本轮不推荐这三个方案晋级，停止等待科研审核。

## 复现与归档边界

需冻结P1本地工作区、RCR-02既有私有基线/对象1视图、DAVIS与CFA固定F7捕获（KVR-01 drift-straight、KVR-01.1 soapbox）。从本目录运行；输出均应指向新的私有目录，原预测/权重只读。先audit_inputs.py，再mechanism.py；run_quality.py的参数见--help。新Q100 soapbox后用summarize_quality.py --control比对既有P1；F/D完整运行后汇总，只在next=I时运行I。当前结果next=STOP，复核只需读取CSV/JSON或运行离线汇总，不应重跑模型。

`run_quality.py`实际复用固定RCR-02 runner与评价定义，`representatives.py`是唯一新策略。`verify_geometry.py`只审查索引数学，未运行模型。代码身份在[新候选全长前源码快照](evidence/code-identity.json)，[证据原始字节清单](evidence/MANIFEST.json)绑定完整交付。私有权重、原视频、预测大张量、控制npz和凭据不上传；有序ID与动态切分采用小型gzip JSONL归档。

GACP Bootstrap verified，固定协议7cb657f255f51423e608fca3f0fa49d08f4b9202；recover为source_integrity=verified、source_trust=not_independently_verified、partial=true、stale=false、errors=[]、executable=false。Issue #31为用户直接授权的人工交接，不制造正式任务UUID、Approval/Claim/Result或任务状态迁移。[接入证据](evidence/gacp-bootstrap.json) · [恢复状态](evidence/gacp-recovery.json)。后续补读参考时Node API曾在TLS前ECONNRESET，Connector也曾传输失败；Git HTTPS和显式同代理的PowerShell REST正常，作为环境差异单独记录，未修改协议或降低TLS校验。[网络使用记录](evidence/network-experience.json)。仅在独立分支普通成果归档、回读及Issue回执，不替换Q75、不合并或启动后续扩展。
