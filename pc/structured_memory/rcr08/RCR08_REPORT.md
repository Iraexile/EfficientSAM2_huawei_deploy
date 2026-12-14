# RCR-08：Q50-R1 Mate 80 原生验证与四级累计消融

新增原生语义控制 **PASS**；唯一四臂16次组 **完整完成**；Q→R探索晋级门 **PASS**。
R六视频418帧、E预指定三视频209帧完整完成；R相对匹配S/Q六视频质量门 **PASS**。E其他三视频按用户精简协议DEFERRED。
建议将SCMA+R1作为独立研究候选提交科研审核；这是小样本、六视频对象1探索，不替换冻结基线。

## 结果：原生语义与实际减量

R实际dog F0–F7对冻结生产共用RCR-06同状态参考，完整MA最大绝对误差 **2.8133392333984375e−5**；E对独立原E0/C0参考为 **3.090500831604004e−5**，均通过atol=rtol=1e−4。R四层S64和SMR顺序、E原SMR顺序精确一致；新增两控制各有F0–F6共63项原字节相等。R四层代表更新原字节保留、B/C均值原字节匹配。浮点参考容差PASS不等于R与未压缩S逐位相同。
新增20个R/E形状导出共90项独立语义及260项ORT检查通过；S07实际探针保留下游全部原输出。每个原生R紧凑张量524,288个FP32，恢复张量1,048,576个，静态契约为2048×256/4096×256；其他10长度覆盖和局限见正文。
[R控制](evidence/control-R.json) · [E控制](evidence/control-E.json) · [逐图摘要](evidence/export-summary.json) · [冻结源码](evidence/formal-code-identity.json) · [最终来源边界](evidence/source-provenance-final.json)

## 结果：唯一四轮同批原生性能

差值和相对节省为source−target，正值是target更快。每轮数值为11稳态帧累计；主要比较单位n=4轮。以下相对百分比为逐轮比率的平均/中位数，不是池化均值之比。

| 对照 | MA差均值 ms/11帧 | MA节省均值 % | 中位 % | 正向轮 | MA%描述95%区间 | E2E节省均值 % | 中位 % | E2E%描述95%区间 |
|---|---:|---:|---:|---:|---|---:|---:|---|
| E→S | 4023.512500 | 7.892554 | 7.324315 | 4/4 | [3.999609, 11.785498] | 3.281820 | 3.014526 | [1.431343, 5.132298] |
| S→Q | 2971.072500 | 6.349336 | 6.106439 | 4/4 | [5.151348, 7.547324] | 2.607438 | 2.703855 | [1.712621, 3.502255] |
| Q→R | 2108.567500 | 4.811497 | 4.969707 | 4/4 | [1.847000, 7.775994] | 1.655272 | 1.418604 | [0.475335, 2.835208] |
| E→R | 9103.152500 | 17.909509 | 18.016409 | 4/4 | [14.809825, 21.009192] | 7.365959 | 7.174554 | [5.581826, 9.150093] |
| S→R | 5079.640000 | 10.863598 | 10.576022 | 4/4 | [8.863453, 12.863744] | 4.220711 | 4.103327 | [3.061221, 5.380200] |

| 轮 | E→S MA ms | S→Q MA ms | Q→R MA ms | E→R MA ms | S→R MA ms | Q→R E2E ms |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 5815.940000 | 2801.760000 | 1869.000000 | 10486.700000 | 4670.760000 | 1309.240000 |
| 2 | 3201.870000 | 3526.100000 | 1088.100000 | 7816.070000 | 4614.200000 | 1220.610000 |
| 3 | 4206.340000 | 2661.270000 | 2464.460000 | 9332.070000 | 5125.730000 | 1862.370000 |
| 4 | 2869.900000 | 2895.160000 | 3012.710000 | 8777.770000 | 5907.870000 | 3033.820000 |

以下Mean/P50/P90为每臂44个稳态帧的描述分布，帧并非独立重复；进程HWM为四次作业最大观察值，不是MA专属内存。

| 臂 | MA Mean / P50 / P90 ms | 原生帧 Mean / P50 / P90 ms | 进程HWM max KiB |
|---|---|---|---:|
| E | 4616.230 / 4593.100 / 4761.243 | 10822.055 / 10789.950 / 11056.270 | 5633356 |
| S | 4250.456 / 4251.220 / 4333.277 | 10465.973 / 10460.550 / 10585.280 | 5669868 |
| Q | 3980.358 / 3986.710 / 4060.701 | 10192.823 / 10195.450 / 10307.250 | 5499812 |
| R | 3788.670 / 3768.545 / 3893.019 | 10024.050 / 10012.750 / 10145.530 | 5579580 |

| 臂 | Predict Mean/P50/P90 ms | 图Build Mean/P50/P90 ms | BuildMemory Mean/P50/P90 ms |
|---|---|---|---|
| E | 3438.800 / 3436.380 / 3487.810 | 138.867 / 161.298 / 201.979 | 216.618 / 215.201 / 227.674 |
| S | 3052.635 / 3052.025 / 3083.124 | 174.377 / 214.222 / 241.907 | 219.148 / 218.899 / 230.315 |
| Q | 2853.208 / 2850.805 / 2885.151 | 136.165 / 154.179 / 192.244 | 215.599 / 214.339 / 225.153 |
| R | 2672.251 / 2669.825 / 2699.858 | 102.202 / 76.872 / 197.663 | 218.481 / 217.160 / 230.433 |

上述分项是已有嵌套观测，不相加，不把差值直接解释为某个算子微架构原因。E→S/S→Q含图表示及原生工程差异；Q→R为完整候选实际净变化，并非单独Query FLOPs因果隔离。自然全长数据不进入此表。
[每作业累计](evidence/formal-run-timings.csv) · [逐帧原始计时](evidence/formal-frame-timings.csv) · [完整配对](evidence/formal-paired.json) · [环境/长度覆盖](evidence/formal-observations.json)

### 冻结晋级决定

**PASS**。完整冻结四轮Q→R MA相对节省平均4.811497%、中位4.969707%，4/4正向（逐轮2.482794%至6.823779%）；11帧累计差均值2108.5675ms。各轮均有正净收益，幅度可辨，描述区间MA节省[1.847000%,7.775994%]提供辅助而非新增显著性门。E2E平均/中位相对节省1.655272%/1.418604%，满足不超过2%降速限制；n=4仍仅探索，不声称稳定或生产端到端加速。R对Q片段主J&F下降0.111045pp，R对S亦通过1pp及稳定性门。16次完整独立片段、相同HAP/SO/CPU FP32四线程及冻结源码；144份S/Q实际历史前缀直接逐字节相等，共同前七帧SHA一致，每臂四次完整logits SHA一致。温度和系统Lite二进制锚UNKNOWN保留，位置平衡及本批一致结果支持有限探索晋级，不视为已消除热/历史环境不确定性。

片段主F1–F16/活跃F7–F17质量如下（四次独立运行的分数均值；相同预测不当作质量独立统计证据）：

| 臂 | 主J | 主F | 主J&F | 活跃J&F |
|---|---:|---:|---:|---:|
| E | 95.523964 | 98.370903 | 96.947434 | 97.747305 |
| S | 95.524362 | 98.373359 | 96.948860 | 97.748462 |
| Q | 95.390831 | 98.336803 | 96.863817 | 97.621237 |
| R | 95.279557 | 98.225987 | 96.752772 | 97.449724 |

本轮S/Q历史前缀直接逐字节匹配：**True**，144份原生logits。四臂各自四次完整logits的SHA一致性见observations；所有共同前七帧SHA一致为 **True**。此为实际前缀而非所有视频的重新运行或系统库字节证明。
[逐帧片段质量](evidence/formal-frame-quality.csv) · [原始前缀逐字节核验](evidence/SQ-historical-prefix-readback.json) · [晋级决定](evidence/GATE_DECISION.json)

## 对实测机制的解释及反例

R对Q的每轮MA相对节省为4.302455%、2.482794%、5.636959%、6.823779%，全部保留；平均4.811497%、中位4.969707%。每帧平均完整MA Q3980.3584→R3788.6705ms，实际净省191.6880ms。理论Self QK/PV减少1/3不意味着完整MA减少1/3：Cross、FFN和完整输入投影仍在，恢复与布局是真实候选成本。

已有分项观察：Predict平均2853.2080→2672.2509ms，图Build平均136.1653→102.2019ms，BuildMemory平均215.5994→218.4814ms。分项反映本批实际执行，不能相加或当作独立隔离的算子因果实验。尤其Q/R的MS只差10,848字节，而Build观察差约33.96ms，不能仅用文件大小解释；转换后图执行规划、packing、分配及其他具体贡献没有独立测量，均UNKNOWN，不为解释再做拆图或重复profiling。

S→Q与Q→R的四层Self核心算术**绝对**减量同为约17.18GFLOPs，但完整MA每帧平均差分别约270.10ms与191.69ms。该反例直接否定“延迟随Query FLOPs线性下降”的外推；S/Q图表示差异较大而Q/R表示更接近，后续近似状态也不同，不能把两级节省差全归于某一个kernel或恢复算子。四级累计降时用同轮直接E→R计算，不串加百分比或混入RCR-04绝对耗时。

R的最大记录进程HWM为5,579,580KiB，Q为5,499,812KiB；本批R没有表现为更低的进程峰值。此HWM包含全流水线及初始化，并非Self/MA专属；不能据此独立断言恢复算子的峰值开销，或因Query减少就宣传整体内存必降。四臂原始HWM与频率保留，温度及系统Lite二进制身份UNKNOWN。

E2E平均相对节省1.655272%、中位1.418604%，描述95%区间[0.475335%,2.835208%]；即使本批区间为正，按用户精简协议仍不宣称稳定或生产E2E加速。片段R相对Q主J&F下降0.111045pp，活跃范围下降0.171513pp、最差F10下降0.344669pp；通过1pp及稳定性门不等于无误差。完整六视频分布必须另行报告，不能由该dog片段或PC旧结果代替。


## 结果：完整原生因果质量

| 视频 | 帧 | S J&F 历史匹配 | Q J&F 历史匹配 | R J&F 本轮 | ΔR−S pp | ΔR−Q pp | E J&F 本轮 | R质量门 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| dog | 60 | 97.510086 | 97.541197 | 97.444484 | -0.065602 | -0.096713 | 97.508906 | PASS |
| drift-straight | 50 | 97.333064 | 97.124487 | 97.258769 | -0.074295 | 0.134282 | DEFERRED | PASS |
| soapbox | 99 | 93.308456 | 92.882792 | 92.710048 | -0.598409 | -0.172745 | 92.991725 | PASS |
| bike-packing | 69 | 81.442949 | 81.422959 | 82.006791 | 0.563842 | 0.583832 | DEFERRED | PASS |
| kite-surf | 50 | 44.428023 | 44.327423 | 44.361152 | -0.066871 | 0.033730 | 44.512543 | PASS |
| goat | 90 | 94.872687 | 94.797966 | 94.753089 | -0.119599 | -0.044877 | DEFERRED | PASS |

六视频等权去首尾 J / F / J&F：

- S: 82.724534 / 86.907221 / 84.815878
- Q: 82.342186 / 87.023422 / 84.682804
- R: 82.342752 / 87.168692 / 84.755722

E共同覆盖仅dog/soapbox/kite-surf三视频，等权 J / F / J&F：

- E: 76.127621 / 80.547829 / 78.337725
- S: 76.111685 / 80.719359 / 78.415522
- Q: 75.632921 / 80.868020 / 78.250471
- R: 75.446582 / 80.897207 / 78.171895

不得把E三视频平均称六视频或全量累计质量。以下保留R最差活跃帧差（含困难末帧），不能用主均值掩盖尾部。

| 视频 | 对照 | 活跃Δ pp | 最差帧 | 最差Δ pp | 新连续空Mask | 连续≥10pp下降 | 门 |
|---|---|---:|---:|---:|---:|---:|---|
| dog | S_to_R | -0.073533 | F14 | -0.651650 | 0 | 0 | PASS |
| dog | Q_to_R | -0.109700 | F48 | -0.833163 | 0 | 0 | PASS |
| drift-straight | S_to_R | -0.114046 | F49 | -1.337856 | 0 | 0 | PASS |
| drift-straight | Q_to_R | 0.123295 | F49 | -1.143836 | 0 | 0 | PASS |
| soapbox | S_to_R | -0.631077 | F29 | -2.208384 | 0 | 0 | PASS |
| soapbox | Q_to_R | -0.173320 | F26 | -2.454727 | 0 | 0 | PASS |
| bike-packing | S_to_R | 0.579115 | F68 | -1.872293 | 0 | 0 | PASS |
| bike-packing | Q_to_R | 0.629537 | F45 | -1.281917 | 0 | 0 | PASS |
| kite-surf | S_to_R | -0.221605 | F49 | -6.319227 | 0 | 0 | PASS |
| kite-surf | Q_to_R | -0.006438 | F45 | -5.481560 | 0 | 0 | PASS |
| goat | S_to_R | -0.132594 | F18 | -0.798030 | 0 | 0 | PASS |
| goat | Q_to_R | -0.053152 | F88 | -0.872749 | 0 | 0 | PASS |

新全长共同前七帧logits原字节核验：**True**。中断前保留的27帧与bike-packing完整重放前缀直接逐字节一致：**True**，详见恢复前缀证据；原不完整27帧不混入正式性能或完整质量。后续状态逐帧Bank/Pointer哈希与字面FIFO变化完整保留，分歧是各臂真实因果反馈，不表示数值相等。kite-surf低绝对质量与困难末帧是实测限制，不能把相对门PASS当产品质量合格。
[逐帧质量](evidence/full-frame-quality.csv) · [逐视频J/F/J&F](evidence/full-video-quality.csv) · [覆盖/稳定性](evidence/full-quality-summary.json) · [反馈变化](evidence/full-feedback.json) · [前七帧](evidence/full-early-logit-checks.json) · [恢复前缀](evidence/interruption-replay-prefix.json) · [全长自然计时（仅描述）](evidence/full-frame-timings-descriptive.csv)

## 可视化交付与本地媒体

full R six videos; E three; matched historical S/Q, system runtime binary UNKNOWN
全部H.264 MP4已全解码检查，固定10fps离线播放；PNG来源和选择理由在索引。原图/衍生媒体未上传公开仓库。以下是私有visualization目录内相对名，绝对可打开路径在本地index-private.json与用户最终回执。

| 文件 | 帧/尺寸 | 原始字节SHA-256 |
|---|---|---|
| dog.mp4 | 60帧 [1920, 900] | `24b64bed2e816aa4a1b99053d0d5a076ad0dc5049dcc50554b8b5e5a9b53f7b0` |
| drift-straight.mp4 | 50帧 [1920, 900] | `16cc7a8800740b578460e5fe7fb413a61a10a5d682e9eae0180e926ac3357486` |
| soapbox.mp4 | 99帧 [1920, 900] | `db7b64a2450ca0d627103fd58ff9576082eb5eb50229d42dd949f20c488e363d` |
| bike-packing.mp4 | 69帧 [1920, 900] | `c81f19bb0924b369c37ca895bcca3fac23e8e4aa70fc56c1a7fa39c3c26d3198` |
| kite-surf.mp4 | 50帧 [1920, 900] | `b59700176f0857056f8bc596b6662ac8de1cb2151163f0ddeb7f979a555106e7` |
| goat.mp4 | 90帧 [1920, 900] | `616a8d71b39518565f595412228276b76c62612acae73c833c18c658f51c9bc3` |
| RCR08_native_comparison.mp4 | 418帧 [1920, 900] | `bc17c2105950455df11d93be3634380383527a0db8d471b3005987ae016e35e8` |
| RCR08_keyframes.png | [1920, 4900] | `b84205a4b32f45844429b7299ea8682bb16ab2360f4ab2f783f6a19c0eeeecd3` |
| keyframe_dog_F007.png | [1920, 900] | `096803950ea51c96f358313aa99f15c337c2b51288a3f094fc0578e7718e3a29` |
| keyframe_dog_F010.png | [1920, 900] | `71f7e7c077b2a7aa70c7a11ce2653beedee307fed142986d4999dd561685b54f` |
| keyframe_dog_F014.png | [1920, 900] | `91c47da25ae2244b6f347246c6cdb163795fda4d9cbd14d770bd54d35a3d94af` |
| keyframe_dog_F046.png | [1920, 900] | `5cca822da7ce43be01c57b3891075aa028b91b834e46debe4cab4a42ce43b8a1` |
| keyframe_dog_F048.png | [1920, 900] | `ae91047c0b5c2008dff96b6595d541f982555aa791ccd6c38d7ac2c5e80c1e5c` |
| keyframe_dog_F052.png | [1920, 900] | `efb0095f166917069bf6683a7593f91b5e50706316a733fb2d6f417e37aa2e72` |
| keyframe_soapbox_F007.png | [1920, 900] | `2ec36891399690377e38296d0fee0b9f2795d4a7e3dbf9d63369003911ede116` |
| keyframe_soapbox_F009.png | [1920, 900] | `e99a679af410663c3982badcff9e7317d5704b430a2a0987bd4a4318962f146a` |
| keyframe_soapbox_F018.png | [1920, 900] | `4eb96139fbd18f9ca377eba593a2ae4c55784d87518f7a43b76e80c3bb426a00` |
| keyframe_soapbox_F025.png | [1920, 900] | `0b3bf532825268e73c6c84fcb0feefb59d7a65ab299f272bbaf9db42c7298452` |
| keyframe_soapbox_F026.png | [1920, 900] | `716472bbd91ac7d6e4354de9d0f9d281f62b912bdf3e4919fbd5c497aa6db799` |
| keyframe_soapbox_F029.png | [1920, 900] | `ff1e69862acfc0d7afb57faa1bfec297fdbc3cb54ff26753cd21e682ba759c95` |
| keyframe_soapbox_F038.png | [1920, 900] | `7874ab8eeea00aae19a23148fff40f5dc42e33b92a5198f4146c2e663021e425` |
| keyframe_soapbox_F079.png | [1920, 900] | `5571107e48b66efd9b735286e48043d115c1d1f8c1aaef9bca27f4b21fe51d5f` |
| keyframe_kite-surf_F007.png | [1920, 900] | `928ac15aaca0e027654216a2f2da3baa98301acbedee7fd8d0960109e167550a` |
| keyframe_kite-surf_F012.png | [1920, 900] | `5d08c643baf2cefe0156ab6bd0ed26320734cf5d993e6008b96be3b8b0c2f2b7` |
| keyframe_kite-surf_F019.png | [1920, 900] | `c26c81b0904c4521315224e2ada64f203717bb89d254c9d06e80ce7ae23c224f` |
| keyframe_kite-surf_F020.png | [1920, 900] | `c64c028ad81081223dc66bec57fa4010261971949433c52b5d6c9f470c7a77c6` |
| keyframe_kite-surf_F045.png | [1920, 900] | `911b87c6084256115d950692c4880152dd0414aed350160e310b25c3d255d3fa` |
| keyframe_kite-surf_F049.png | [1920, 900] | `8094b33a5b808eeb9870e74de21ff8393581bf6308c45988039e8cfc82386f59` |

[媒体覆盖/身份](evidence/visualization-index.json) · [逐帧对齐标量索引](evidence/visualization-alignment.json)

## 协议、固定来源与执行身份

任务为 [Issue #34](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/34)，Issue ID 6980439699；原文 UTF-8 SHA-256 `151f00b1c3c316719e941187da4c775ab43c8d83d2e35fe3b2d95f7d65c82dbd`。两条用户补充均在正式计时为0时读取并前瞻性采用：可视化评论7672320689、精简协议评论7672363912，身份/原文哈希见 [task-source](evidence/task-source.json)。原12次Q/R和16次四臂的28次计划，按授权改为唯一16次四臂组；没有先看性能再删臂/轮或另做ABBA。控制不计为正式重复。原始协议、补充与实际分支分别保留于 [PROTOCOL](PROTOCOL.md) 和 [FROZEN_PLAN](evidence/FROZEN_PLAN.json)。

独立分支 `codex/rcr08-mate80-r1-ablation`，父成果 `03aaf9cd6330263904e025a7eece4b22172167bc`；RCR-04 `5cc17bbae26ede2259d5deb620e86b113a910d73`、RCR-06 `8e9afb1f4b9d254329d4ded96454a404d7f94328` 为冻结依据。旧Q50质量失败、RCR-03 CPU稳定性FAIL、RCR-05 F/D/I三路soapbox失败和RCR-07 R2性能不一致均不改变。PC历史不是本轮原生对照，不将旧绝对时间相减。

### 四臂与因果反馈

| 臂 | 实际算法身份 | Self代表数 | 条件帧Dense Cross Key |
|---|---|---:|---:|
| E | 项目原EfficientSAM2 E0/C0 full-condition + 原SMR研究配置 | 4096 | 4096 |
| S | RCR-04 P1+B2，KVR R0，每帧重算条件K/V | 4096 | 2048 |
| Q | 同S + 冻结Q75，右下缺失更新复制右上 | 3072 | 2048 |
| R | 同S + RCR-06原A/D棋盘格R1，B/C共享(A+D)/2更新 | 2048 | 2048 |

E不是原始SAM2或其他权重，也不冒充论文全部默认配置：原 `p0_smr_trace.build_predictor('topk')` 的 topk=True、drop_ratio=.95、temporal_stride=1、disable_WB=True、整帧MTP删除关闭、随机/均匀mask关闭。tiny checkpoint SHA `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`；checkpoint/helper/vendor/config/evaluator共57项现存原始字节与冻结RCR-07身份再次匹配，没有为此调用模型。[模型来源核验](evidence/reference-model-source-identity.json)。E只做现有CPU图split-input ABI适配；使用full-condition原始Cross logits计算原SMR，完全没有S64/Top128筛条件Key。E不执行无意义的128-block host抽取/排序。四臂仍共同使用B2原生工程路径，因此E→S是统一host的累计工程/算法对照，不是未修改原app walltime，不把全部差异归因于SCMA模块。

```mermaid
flowchart LR
  I[真实RGB/首帧提示] --> EN[共享Encoder]
  EN --> SA[每层Self: 全量输入投影/RoPE]
  SA --> Q[4096/3072/2048 Query<br/>完整4096 K/V]
  Q --> U[矩形Attention/输出投影<br/>固定恢复+各位置原residual]
  U --> CA[E全条件 或 S/Q/R S64+Top128 Cross]
  CA --> F[每层共享FFN/完整4096位置]
  F -->|L0-L2 下一层| SA
  F -->|L3| D[Decoder/原始logits]
  D --> ME[Memory Encoder/BF16舍入值FP32 Bank]
  D --> P[有效Object Pointer]
  CA --> FIFO[原SMR: 每层204有序ID/FIFO]
  ME --> NEXT[下一帧真实因果状态]
  P --> NEXT
  FIFO --> NEXT
```

每次独立force-stop/start；F0真实提示，F7开始四层干预；Mask和有效Pointer真实反馈给后续Bank，未来GT只后置评分。BankEntry.ptr沿用score无目标时替换noObjPtr的原逻辑，FIFO沿用逐层204个升序ID及五历史项。Bank特征是BF16舍入值存入FP32 vector，不能称物理BF16 Bank；单个4096×64条件特征1MiB，不等于整个进程内存。原生位置ID接口保持int32，诊断存档及选择ID使用int64不代表接口改为int64；历史KVR int64输入预检FAIL保留。

### 新恢复与图表示的控制范围

R保持全部4096行Q/K/V输入投影及原位置RoPE，按冻结cell-major A/D顺序Gather2048行Q，一次规则矩形MatMul/Softmax/MatMul，完整4096 K/V，一次2048行输出投影。块内均值一次计算并供B/C共享，A/D更新原样，各位置始终使用自身原residual。ONNX实现用stack/reshape/permute代替PC index-copy以兼容现有算子，所有恢复、分配及布局成本计入工程候选；未增加Kernel或优化变体。

S/Q直接复用冻结MS字节。新增R/E各S07–S16导出、转换一次；同一转换器2.11.0、ONNX、无量化/FP16 override。R/E逐图以真实状态对冻结独立语义参考、ORT全部输出检查，整数严格相等，浮点atol=rtol=1e−4；见 [exports](evidence/exports/) 与 [graph-identities](evidence/graph-identities.json)。所有正式/全长派发（含保留的未完成尝试）的实际主机资产原字节、固定分臂MS及共同模型/位置、重叠输入身份在发布前统一核验，硬链接仅哈希一次：[模型/输入字节核验](evidence/dispatch-asset-integrity.json)。这不冒充受保护系统Lite二进制的认证。部分ONNX推断维度为0，表示未解析，不能当成真实零维或已独立测得rank。实际S07探针保留13个下游原输出，无图裁剪；四层紧凑数据各524,288个FP32，按2048×256静态契约逐值核验，恢复各1,048,576个FP32。未做逐算子硬件计数，未独立打印中间Tensor运行时rank字段；其他长度结合静态图身份及实际运行覆盖，不伪称都有中间探针。

MS每图字节：E 57,371,336；S 74,717,776；Q 57,449,880；R 57,439,032。S/Q的旧图表示混杂仍在，E/S差异也包含图包装/常量表示；Q/R大小接近不证明所有优化完全相同。因此报告完整候选净收益，不把全部延迟差解释为Query FLOPs。

## 原生环境、计时与配对

Mate80/VYG-AL00，MindSpore Lite CPU FP32，请求4推理线程，进程总线程数由日志另报。实际native host编译为BiSheng clang++、aarch64-linux-ohos、**−O0 −g**；这不代表预编译Lite kernel编译选项。四臂使用同一签名HAP及同一封装ARM64 libkvr02_probe.so，身份见 [build-identities](evidence/build-identities.json)、[compiler-flags](evidence/compiler-flags.json)。安装保留数据，无卸载/清理；主工程五处临时适配已按原字节恢复。[恢复证据](evidence/app-source-restoration.json)。

本轮读取已安装HAP和/proc/app/maps被正常设备权限拒绝，未绕权限。系统MindSpore Lite实际二进制SHA/语义版本、kernel编译选项均 **UNKNOWN**；打包host SO哈希不能替代系统运行库。RCR-04原报告“运行库二进制已固定”的措辞不能据本轮已取得的HAP/host库清单扩展为系统Lite字节认证，历史报告原样保留。相同会话、相同实际安装环境支持四臂比较，但没有密码学证明系统库跨历史不变。

正式顺序四轮 `ESRQ / SQER / QRSE / REQS`：每臂各位置一次，有序相邻对平衡；各18帧独立因果片段，F7–F17共11帧累计为一作业；每轮直接配对，n=4而非44个独立帧。原始288帧完整保留，正式稳态176帧只作描述分布。先算每轮 `(source−target)/source`，再报平均/中位相对节省，不能把比率均值误写为总均值之比。正向轮数、范围、全部负向轮和小样本t描述区间均保留。t区间近似独立正态轮差，n=4不支持总体显著性或消除热漂移；不另加显著性门，不追正追加计时。

完整MA边界是 native/kvr02_video.cpp:293–552：包含Token化、BuildVideoMemory、实际图Build/Feed/Predict、Gather/布局/恢复、输出拷贝、FIFO和输出已拷贝后的图释放。每帧复用同样“复制后释放”生命周期；不让某臂长期保留图。原生帧边界242–608还包括缓存输入读取、Encoder、Decoder、Memory Encoder及Bank更新；排除传输、初始化/UI、GT评分。正式关闭诊断，质量logits写盘及STATE/FIFO观察在帧计时之后。已有Predict、图Build、BuildMemory为嵌套分项，不相加成完整MA。开始/结束频率、loadavg、进程HWM仅观察，不证明全程温度相同；温度无法取得则UNKNOWN。HWM是进程全路径峰值，不能解释为MA专属峰值。

门预先固定：Q→R MA平均/中位相对节省均>0、至少3/4轮正向且净收益可辨；E2E平均/中位降速≤2%；R相对Q及可匹配S的片段J&F下降≤1pp，无新增连续空Mask≥2或连续≥5帧下降≥10pp。主片段质量F1–F16，干预F7–F17另列。E2E区间含0不声称稳定端到端加速。完整组后单独记录GATE_DECISION，未通过或不可辨就停止新增C，不调阈值。

## 全长质量、历史复用与覆盖边界

仅在晋级门通过后新增R六视频418帧；E有效但旧证据缺失时只补dog/soapbox/kite-surf三视频209帧，其他E三视频为前瞻性DEFERRED。R对S/Q逐视频≤1pp和稳定性门分别报告；单个失败不删其他授权视频。主J/F/J&F去首尾、视频等权，另报F7–末帧、最差帧、空Mask及真实Bank/Pointer/FIFO反馈。只有对象1，不是Val30/61对象或产品验收；低绝对kite-surf及困难末帧保留。C自然计时仅描述，不和正式四轮合并。

历史S/Q十二个完整原生运行836帧：原CSV由固定RCR-04清单认证，实际旧logits原始字节逐帧SHA、FP32有限性、逆resize后的Mask像素数和RGB/GT身份核验；直接复用旧J/F而不重新跑旧推理/评分。[历史恢复索引](evidence/historical-prediction-index.json)。质量复用另以前瞻性规则约束：旧S/Q十种MS、共享模型/输入原字节和host语义匹配，并要求本轮四次S及四次Q的dog F0–F17共144份实际logits与各自旧全长前缀直接逐字节相等，覆盖所有10种动态图长。它比模型名或Q100容差强，但不是所有视频全量运行重新证明，更不消除未知系统库锚；不隐瞒历史来源。若不匹配则只能历史参照，不能写严格质量门PASS。

正式及新全长评价采用同RCR-04的1024×1024 FP32 logits，双线性align_corners=False逆向回原GT尺寸后>0，GT==1；其他对象/void按冻结对象1契约当非目标，不另换指标定义，不作平滑。STATE的FNV仅覆盖该帧新BankEntry.feat及有效ptr，不是整个历史Bank，只作反馈身份/分歧诊断，不当逐字节数值证明；实际FIFO原始ID序列直接归档。F0–F6共同未干预路径与后续真实因果分歧分开检查。

## 计算量与机制边界

四层Self QK/PV为E/S 68.719477、Q 51.539608、R 34.359738 GFLOPs，R对Q该部分−1/3。全部输入QKV投影共同6.442451 GF，Self输出投影分别2.147484/1.610613/1.073742 GF。计算采用乘加2FLOPs，不包含softmax、RoPE、归一化、索引、恢复、分配等，也不代表整个模型。各形状Cross、K/V投影、FFN及S64的单独代数条目在 [theoretical-cost](evidence/theoretical-cost.json)。

tail = 5×204历史SMR +4096 recent+4×min(frame,16)指针；F7为5144，S16为5180。E Cross K/V为9240→9276，S/Q/R为7192→7228；所有4096位置Cross Query不减，S64的64查询只用于条件Block筛选。S/Q/R条件K投影仍全4096，V投影才基于所选2048条件Token；本轮无跨帧投影缓存。Q/R相同Cross/FFN预算，R不减少K/V Projection。主Self收益会被这些剩余成本和实际图/内存布局开销稀释。没有通过一次总时差确认DRAM瓶颈、cache miss、调度或融合原因；这些微架构归因为UNKNOWN，不臆测新的算法结论。

## 本地可视化、公开证据与GACP

所有MP4/PNG来自现存真实原生Mask及同帧RGB/GT，不为可视化新增推理。六面板 `RGB | GT | E / S | Q | R`，统一红色.45透明度和一像素黄轮廓；评分在原尺寸，展示等比letterbox另行处理。逐帧原编号、对象1及各臂J/F/J&F，F7干预、历史/缺失标签明确。10fps是离线播放速度，不是真机FPS。PNG选择固定F7、S活跃帧分数最近中位数（最早破平局）、各方法最差活跃帧和预指定方法对最差差值，保留困难例及末帧；另存每个选中帧的全尺寸六面板PNG，便于PPT使用。逐帧源文件/预测哈希和Shape/像素对齐、全解码帧数/编码/FPS、媒体SHA见最终可视化索引；本地绝对路径只放私有索引及用户回执，仓库无原图、视频或预测Tensor。

公开原始标量CSV/text、实际源码、源/图/输入/构建身份、控制及全部统计；私有权重、ONNX/MS、大Tensor、HAP/SO、凭据与媒体不上传。完整公开文件清单以原字节SHA-256固定（排除清单自身）；远程固定ref逐文件回读另核验Git blob SHA1。重现边界见 [REPRODUCE](REPRODUCE.md)。

GACP已实际bootstrap/recover：repository1470223827、固定协议7cb657f255f51423e608fca3f0fa49d08f4b9202，source_integrity verified、source_trust not_independently_verified、partial=true、stale=false、executable=false。正式信任锚未解决，用户直接授权人工执行。Issue34没有正式task UUID，不伪造定义哈希或机器可领取状态；ordinary-artifact/v1人工关联和独立远程原字节核验分开。发表回执后还需实际recover，不把CLI未投影人工Issue当作已验证正式Result；不创建Approval/Claim/Result，不推进状态。

本轮真实协作体验：恢复能重新核验固定协议及远程任务来源，但不能据此推断本地执行器、回传服务或设备进程仍存活。必须结合本地逐作业journal、完整结束标记和原始资产判断，才避免把“launch=running”的过期记录当作完成或盲目重跑。中断恢复后PATH与沙箱读取权限有变化；明确CLI绝对路径、同进程代理/临时凭据和正常权限审批后可恢复，没有修改协议或为测试产品改变科研目标。既有cv2依赖的沙箱读取被拒绝后，原评分脚本在获准的正常执行环境继续，评价器/依赖未替换、设备模型未重跑。这些是执行环境/恢复边界，不能笼统记为新的GACP网络故障或科研算法FAIL。

技术失败/限制保留：此前自动审批额度中断，E控制启动和R离线核验未执行；继续后经正常审批恢复，没有重复已完成R设备控制或绕审批。早期R控制回传服务中断后回收同次缓存，未重跑该控制。后续C的主机执行器/服务在会话中断后停止，设备应用也已不在运行；终止原因UNKNOWN。bike-packing原尝试只完成F0–F26、probe为空且无完整PASS，27份有限原生预测及原始CSV/报告完整保留，不当算法质量FAIL，不混入接受的全长或正式计时。普通shell和debug-shell读目录被拒绝；官方 `hdc file recv -b` 正常调试文件接口成功回收数据，未使用root或更改设备权限。没有序列化Bank/Pointer/FIFO checkpoint，因此仅这一未完成片段从F0恢复为 `quality_bike-packing_R_resume1`；已完整三个视频不重复。没有新增回收应用、重编译或更换模型HAP/推理代码。原尝试/恢复映射及SHA见 [中断记录](evidence/technical-interruptions.json) 和 [执行映射](evidence/full-execution-map.json)，恢复前缀另直接逐字节核对。E控制缓存里旧R探针/Block文件可能被上传，明确排除E证据，只读取E真实MA/SMR与已重写的早期输出；正式cache另隔离。CodeGraph MCP/CLI可用性和PATH在中断恢复中有波动，已按只读工具恢复定位；旧venv解释器失效，绑定相同Python3.12.16及既有依赖，没有升级科研环境。系统库读取拒绝、温度未知及codec下载TLS技术记录不会被写成算法FAIL，也不会抹掉已有科研FAIL。

