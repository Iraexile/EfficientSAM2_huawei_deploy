# RCR-07：Q50-R1六视频补证与R2独立确认

[Issue #33](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/33)。**建议下一轮独立Mate80验证优先采用R1，保留Q75；本轮不连接设备。** R1六视频对象1均满足冻结相对质量与稳定性门，等权ΔJ&F为−0.045846pp，最差视频soapbox −0.605790pp。R2完成两个视频并通过，匹配两视频平均比R1高0.137224pp，但四个其他视频仍未验证；本轮同预算完整MA没有一致的R2性能优势，soapbox成本差INCONCLUSIVE，drift本次R2较慢。R1已有相对Q75的独立配对净收益，恢复更简单、质量覆盖更完整，适合作为待审核的下一步候选，而不是立即替换已验证Q75。

## 固定来源及实际完成

独立分支 `codex/rcr07-reconstruction-validation`，父成果RCR-06 `8e9afb1f4b9d254329d4ded96454a404d7f94328`。Issue原文UTF-8 SHA-256 `db0b9ea3151971d1f29acc69b70503cc1c5d38731dc82864bb1cd9ec42971ca9`，人工授权与GACP状态见[任务来源](evidence/task-source.json)。[协议](PROTOCOL.md)及[增量代码冻结身份](evidence/code-identity.json)在新增因果运行前固定。

算法没有复制后改写：直接import RCR-06 reconstruction.py和RecoveryTrace。固定2×2 A/D cell-major顺序、2048 Q、完整4096 K/V、原全量Q/K/V投影及坐标RoPE、一次矩形SDPA和代表输出投影、R1块内一次(A+D)/2复用、R2真实四邻域和实际计数归一化；代表不变，每位置加自身原residual，F7起四层干预。原Cross/S64/SMR/FFN/Memory/FIFO保持各臂真实状态。未加入新采样、权重、动态或分层策略。[增量因果入口](run_quality.py) · [冻结算法的哈希与历史证据索引](evidence/identity.json)

| 阶段 | 新增 | 复用 | 结果 |
|---|---|---|---|
| 身份/控制 | 六视频源码、数据、提示及历史结果身份核验 | RCR-06 Q100与几何、RCR-02/03 P1/Q75、旧Q50三视频 | 同契约匹配，旧控制不重跑 |
| A R1 | dog60、bike-packing69、kite-surf50、goat90各一次 | soapbox99、drift50原R1 | 六视频PASS |
| B R2 | drift50一次 | soapbox99原R2 | 两视频PASS；其他四视频NOT_RUN |
| C 同预算MA | 两F7状态，ABBA/BAAB/ABBA各三轮，24正式槽位 | RCR-06 CPU Q100及完全不变的identity入口 | 无一致R2优势；负向轮保留 |

新增因果运行5次、319帧，其中R1补269帧、R2补50帧；1136个F7起帧×层缩形调用。没有重跑旧P1/Q50/Q75、已有R1/R2视频、Q100或局部机制诊断；没有另做恢复微基准和Q75性能对照。

权重SHA-256 `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`；PyTorch2.11.0+cu128、CUDA12.8、cuDNN91900、RTX5070 Ti Laptop，P1 CUDA FP32、TF32关闭、原BF16 Memory存储、相同SAM2可选扩展缺失回退。实际成熟CUDA efficient SDPA与历史匹配。原源码/vendor/evaluator、JPEG/GT和对象1首帧提示字节匹配；对尚需使用的四视频缓存P1 masks离线评分最大差0，两个已验证视频直接匹配RCR-06缓存哈希，未再推理基线。[身份核验](audit_inputs.py)。历史86项必要源文件按固定commit/清单校验并引用，未复制无关历史大文件。

## A：R1六视频因果质量

每次新增运行完整F0→末帧、对象1首帧提示；后续GT仅离线评分，未注入参考未来状态。主口径排除首尾帧、六视频等权；逐视频门为相对P1下降≤1pp，且无新增连续空Mask≥2或连续≥5帧下降≥10pp。分数单位为百分数/百分点。

| 视频 | 来源 | J | F | J&F | ΔP1 pp | ΔQ75 pp | 门 |
|---|---|---:|---:|---:|---:|---:|---|
| dog | 本轮新增 | 96.155949 | 98.741138 | 97.448543 | -0.057153 | -0.084647 | PASS |
| bike-packing | 本轮新增 | 78.791800 | 85.478460 | 82.135130 | +0.611290 | +0.642988 | PASS |
| drift-straight | RCR06复用 | 96.437664 | 98.068904 | 97.253284 | -0.078228 | +0.122520 | PASS |
| kite-surf | 本轮新增 | 39.510561 | 49.590142 | 44.550352 | -0.038332 | -0.090120 | PASS |
| goat | 本轮新增 | 92.476846 | 97.096891 | 94.786869 | -0.106861 | -0.036999 | PASS |
| soapbox | RCR06复用 | 90.666242 | 94.908527 | 92.787384 | -0.605790 | -0.175616 | PASS |
| 六视频等权 | 418原视频帧覆盖 | 82.339844 | 87.314010 | 84.826927 | -0.045846 | +0.063021 | PASS |

P1/Q75六视频等权J&F分别84.872773/84.763906，R1为84.826927。R1相对Q75平均+0.063021pp是点估计，不是总体精度提升的显著性证明。bike-packing +0.611290pp抵消soapbox −0.605790pp等损失，所以接近零的平均不能代表每视频都不变；逐视频最差仍必须单独过门。

| 视频 | F7–末帧J&F / ΔP1 pp | 最差相对帧 / Δpp | 空Mask/新增空Mask | 新空连续/严重下降连续 |
|---|---|---|---|---|
| dog | 97.649599 / -0.064247 | F14 / -0.481072 | 0/0 | 0/0 |
| bike-packing | 81.254240 / +0.629250 | F68 / -1.942942 | 0/0 | 0/0 |
| drift-straight | 97.196180 / -0.118195 | F49 / -1.327448 | 0/0 | 0/0 |
| kite-surf | 44.426501 / -0.181520 | F49 / -5.965401 | 0/0 | 0/0 |
| goat | 94.725342 / -0.118508 | F28 / -0.789501 | 0/0 | 0/0 |
| soapbox | 92.836052 / -0.640953 | F29 / -2.188063 | 0/0 | 0/0 |

**kite-surf的相对PASS不等于绝对质量合格。** P1 J&F仅44.588684，R1为44.550352；J从40.418867降至39.510561而F从48.758500升至49.590142，两分量部分抵消。F49相对P1下降5.965401pp且位于主评分排除的末帧，已在完整干预区间及逐帧证据保留；bike-packing最差F68、drift最差F49也都是末帧，没有借排除首尾隐藏它们。所有视频均无空Mask，但非空Mask并不代表正确分割。

旧Q50仅dog、drift、soapbox有同契约因果证据，其他三视频标MISSING，不重跑或补造；准确索引及可比数值见[质量摘要](evidence/quality-summary.json)。旧Q50 soapbox的−1.857011pp失败及RCR-05 F/D/I失败原样保留。R1六视频对象1不是DAVIS Val30全对象。

![六视频绝对质量与逐帧相对P1变化](evidence/quality-frame-curves.svg)

图包含所有帧（含不进入主均值的首尾），左列绝对J&F，右列相对P1、粉色虚线−1pp，竖虚线F7。右列逐状态自动尺度，不用它判断跨视频误差比例。R2只有两视频橙线；无R2线的面板表示未验证。[逐帧/形状/有序ID](evidence/quality/) · [八条视频臂概览](evidence/quality-overview.csv)

## B：R2独立确认与同视频质量对照

| 视频 | R2来源 | R2 J | R2 F | R2 J&F | ΔP1 pp | R2−R1 pp | 最差相对帧 / Δpp |
|---|---|---:|---:|---:|---:|---:|---|
| soapbox | RCR06复用 | 91.212954 | 94.742594 | 92.977774 | -0.415400 | +0.190390 | F40 / -3.668032 |
| drift-straight | 本轮新增 | 96.639618 | 98.035065 | 97.337341 | +0.005829 | +0.084057 | F39 / -0.454785 |

匹配两视频平均ΔP1：R1 -0.342009pp，R2 -0.204786pp，R2平均高0.137223pp。不能把R2两视频均值与R1六视频均值直接排优。R2两者主门与稳定性均PASS，空Mask、新增空Mask和严重下降连续均0，因而按协议触发C。

R2在soapbox平均分更高，但最差帧−3.668032pp弱于R1的−2.188063pp；drift最差帧则优于R1的−1.327448pp。这是互补而非统一尾部支配。两视频平均质量优势较小，是固定两视频单次运行的点估计，不是重复随机试验的显著性结论，也没有据此改写RCR-06历史0.3pp选择门。

R2本轮仍缺dog/bike-packing/kite-surf/goat四个全长；不能借用R1六视频PASS证明R2六视频通过。此缺口已足以阻止自动推荐R2直接上手机，本轮不为补齐它扩大授权范围。

## 实际契约与因果状态边界

五个新运行的F0–F6 Mask、logits/Memory哈希和有序ID均与各自P1一致，1136次实际调用均Q=2048、K/V=4096、一次SDPA/一次2048行输出投影，返回4096行有限Self更新。GT视图仅含首帧标注。额外对这五个运行**已返回**的完整logits和319份帧×对象Memory数组做np.isfinite直接检查，均PASS，没有为检查重新推理。[逐运行finite-check.json](evidence/quality/)。RCR-06复用运行的有限性边界沿用原报告，不追溯声称已有长视频全Memory逐元素检查。

所有八条视频臂的Mask从F7产生变化，SMR排名从F7、PC消费集合/顺序从F8变化，S64从F8/F9变化。新R2 drift的172次SMR排名均与P1不同、164次消费索引顺序不同，质量仍能过门；这不证明因果状态严格不变。所有比较字段/次数见[摘要](evidence/quality-summary.json)。PC FIFO顺序是从实际消费mask按源顺序重建，未冒充独立原生Gather追踪或端侧生命周期证明；原始哈希也不替代全元素有限性检查。

## C：相同Query预算下完整MA+SMR成本

R2两视频过门后才执行。A=R1，B=R2；两个固定真实F7输入、CPU FP324 intra-op/1 inter-op，原RCR-06 Adapter、CFA Replay和RCR-03 `once` 计时函数均直接导入。增量Adapter只把A/B映射到冻结R1/R2的相同B恢复分支；Q100 identity分支不变，复用已核验的两状态CPU逐位控制。R2必要的形状/单次SDPA/投影及Self/Cross/recent有限性检查并入每臂唯一预热，不另开旧Q100/几何或Q75实验。[增量包装](performance.py) · [CPU控制](evidence/ma-controls.json) · [固定输入/源哈希与Q100复用契约](evidence/ma-inputs.json)

两臂完整串行L0→L3，自己的上游更新进入后续层，Cross复用已有recent logits而非重复算QK，真实SMR反馈计算包含在总时间。输入Bank/history同状态固定，不是整视频性能回放。计时包括实际代表Gather、输出投影、所有恢复Gather/mask/均值/index_copy分配、原residual、S64/Cross/FFN；静态索引可预生成，未预计算更新。Hook安装/模式切换与预热同原路径在计时外。CPU分派沿用成熟flash_attention_for_cpu，没有新Kernel。

每状态三轮ABBA/BAAB/ABBA、各6个A+6个B，共24正式槽位。正差A−B表示R2较快；不与RCR-06旧绝对时间相减，不重复Q75对照。

| 状态 | R1总 Mean / P50 / min–max ms | R2总 Mean / P50 / min–max ms | R1−R2 ms | R2相对降时 | R2正向轮 |
|---|---|---|---:|---:|---:|
| soapbox | 670.972 / 667.347 / 643.257–696.890 | 665.130 / 666.069 / 642.874–691.026 | +5.842 | +0.87069% | 2/3 |
| drift-straight | 662.276 / 664.074 / 639.795–680.931 | 676.000 / 672.673 / 666.494–691.734 | -13.724 | -2.07226% | 0/3 |

| 状态 | MA均值 R1→R2 ms | SMR反馈均值 R1→R2 ms | 三轮总时间R1−R2 ms |
|---|---|---|---|
| soapbox | 632.720→627.425 | 38.253→37.706 | +7.312 / +30.361 / -20.146 |
| drift-straight | 624.008→637.132 | 38.268→38.868 | -32.037 / -0.633 / -8.503 |

soapbox均值R2略快0.871%，但范围重叠，逐轮−20.146至+30.361ms、符号不一致，**成本优劣INCONCLUSIVE**。drift本次R2慢13.724ms（2.072%），3/3轮方向偏R1，但一轮只差0.633ms、两臂范围重叠且仅3轮，不声称总体统计显著或R2普遍更慢。两个状态没有一致R2净性能优势；不因为复杂度先验判慢，也不因soapbox均值正号判胜。负向轮、SMR反馈正负及全部原始槽位均保留。[24槽位原始数据](evidence/timing.csv) · [配对摘要](evidence/timing-summary.json)

两者Self QK/PV均34.35974 GFLOPs/四层，代表输出投影均1.07374 GFLOPs，输入Q/K/V投影不减。R1每层1024×256维块均值再复用到2048缺失位置；R2 Gather临时值形状1×2048×4×256（FP32逻辑8MiB），再有效mask/求和/实际计数及写回。R1块均值逻辑1MiB、缺失更新2MiB；两者完整输出4MiB。直接由冻结实现推导的均值算术约0.524M(R1)与4.194M(R2)浮点加/乘/除/层，忽略索引整数操作；这些是逻辑Tensor大小和算术工作，**不是实测DRAM流量、算子延迟或微架构归因**。数据可入缓存，分配/调度/后续Cross与SMR状态也会不同，总成本差不能全部归因于均值插值。没有额外恢复微基准或profiling分解来追逐正结果。

R1相对Q75的完整MA+SMR独立配对收益只引用RCR-06固定两状态：6.44462%/6.62039%、各3/3轮正向；本轮没有重跑或合并旧/新绝对延迟，也没有通过“R2−R1+旧R1−Q75”推断R2相对Q75。绝对时间在不同批次不同，后台负载/温度原因本轮未测，不能假定已知。

## 候选建议、复现与停止

| 候选 | 因果质量覆盖 | 完整MA证据 | 本轮建议 |
|---|---|---|---|
| Q75 | 已有六视频及Mate80，保留原证据 | 已有PC与真机MA收益，E2E未确证稳定 | 继续保留冻结候选 |
| R1 | 六视频对象1各自过门，非Val30全对象 | RCR-06对Q75两状态正净收益；本轮同预算对照无R2一致优势 | 优先建议下一轮独立Mate80验证，等待授权 |
| R2 | 只有soapbox/drift两视频过门，匹配质量略优但尾部不统一 | 本轮soapbox不确定、drift观测较慢；缺独立对Q75性能证据 | 不直接晋级真机，保留互补价值与四视频缺口供审核 |

这是证据覆盖、简洁性和配对净收益的综合建议，不是单凭局部误差或平均质量选优。R1并非无损等价，kite-surf绝对质量差、跨视频差异、少量固定F7性能状态和端侧部署成本仍是风险；是否进入下一阶段由科研审核决定。本轮停止，不自动补R2四视频、不扩展Val30、不连接手机、不替换或合并Q75。

复现需原已核验工作区vendor/checkpoint、DAVIS数据、RCR-02/03私有缓存及CFA捕获，详见固定父报告；公开仓库只含标量/索引和必要源，不含权重/视频/大Tensor。命令中的变量为外部路径，`$here`为本目录，`$evidence`和`$private`必须为新的空输出目录；已有运行不重跑。

```powershell
$env:PYTHONUTF8='1'
& $python "$here/audit_inputs.py" --workspace $workspace --dataset $dataset --historical2 $historical2 --historical3 $historical3 --out $evidence
$common=@('--workspace',$workspace,'--dataset',$dataset,'--private',$private,'--public',"$evidence/quality",'--historical2',$historical2,'--historical3',$historical3)
foreach($video in @('dog','bike-packing','kite-surf','goat')) {
    & $python "$here/run_quality.py" @common --mode R1 --movie $video
    if($LASTEXITCODE -ne 0) { throw 'Technical failure; do not rerun completed arms' }
}
& $python "$here/run_quality.py" @common --mode R2 --movie drift-straight
& $python "$here/summarize_quality.py" --out $evidence
# 仅quality-summary.json中R2 passed且next=C时：
& $python "$here/performance.py" --workspace $workspace --kvr01 $kvr01 --kvr011 $kvr011 --out $evidence
& $python "$here/summarize_evidence.py" --out $evidence
```

正式实验前私有工作流有一次`utf8-sig`编码名称拼写错误（LookupError），发生在首次推理之前，改为`utf-8-sig`；失败日志保留，未重复任何模型样本。实际科研执行无技术失败，性能负向/不确定记录全部保留。[完成矩阵](evidence/execution-matrix.json) · [原始统计复核](evidence/statistics-readback.json) · [开发记录](evidence/development-controls.json)

GACP已实际bootstrap/recover：仓库ID1470223827，固定协议 `7cb657f255f51423e608fca3f0fa49d08f4b9202`，完整性verified、partial true、stale false、errors空；source_trust仍not_independently_verified，executable false。Issue33为人工任务，普通成果不冒充正式Result，不创建Approval/Claim或推进状态。完整原字节清单见[MANIFEST](evidence/MANIFEST.json)。发布后按gacp-sync另行recover并将回读情况在普通Issue回执/最终答复单列；初始成功不代替最终网络可用性。

**本轮已停止，等待科研审核。**
