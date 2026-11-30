from pathlib import Path
import csv,json
import numpy as np
H=Path(__file__).resolve().parent;F=H/'final_results';reg=json.loads((H/'lifecycle_run_registry.json').read_text(encoding='utf-8-sig'))
def read(n):return list(csv.DictReader((F/n).open()))
def table(rs,cols):
 return '| '+' | '.join(cols)+' |\n|'+'|'.join(['---']*len(cols))+'|\n'+'\n'.join('| '+' | '.join(str(r.get(c,'')) for c in cols)+' |' for r in rs)+'\n'
def num(x):return f'{float(x):.3f}'
life=read('lifecycle_summary.csv');storage=read('storage_summary.csv');idx=read('index_summary.csv');cap=read('capacity_trials.csv');summary=json.loads((F/'summary.json').read_text())
assert json.loads((H/'final_verification.json').read_text())['profile']['status']=='PASS'
perf=[];attribution=[]
for r in life:
 perf.append(dict(policy=r['policy'],baseline='B'+r['baseline'],N=r['samples'],wall_P50=num(r['wall_ms_p50']),wall_P90=num(r['wall_ms_p90']),gather_P50=num(r['gather_gpu_ms_p50']),position_P50=num(r['position_gpu_ms_p50']),migration_P50=num(r['compaction_gpu_ms_p50']),index_P50=num(r['index_ms_p50']),upload_P50=num(r['upload_ms_p50'])))
for policy in ('topk','mtp'):
 d={r['baseline']:r for r in life if r['policy']==policy};b1,b2=d['1'],d['2'];saved=float(b1['gather_gpu_ms_p50'])-float(b2['gather_gpu_ms_p50']);migration=float(b2['compaction_gpu_ms_p50'])
 attribution.append(dict(policy=policy,wall_B1_div_B2=num(float(b1['wall_ms_p50'])/float(b2['wall_ms_p50'])),gather_saved_ms=num(saved),migration_ms=num(migration),gather_saving_minus_migration_ms=num(saved-migration)))
conclusion='\n'.join(f"- {p}: B1 wall P50={num(next(r for r in life if r['policy']==p and r['baseline']=='1')['wall_ms_p50'])}ms，B2={num(next(r for r in life if r['policy']==p and r['baseline']=='2')['wall_ms_p50'])}ms；Gather节省扣除迁移={a['gather_saving_minus_migration_ms']}ms。" for p,a in zip(('topk','mtp'),attribution))
common='''## 测量边界与限制

- 本轮是直接 Vulkan Memory 子系统离线 Trace 重放，不是完整 EfficientSAM2 在线视频推理。没有 CPU feature Gather/Compaction 回退；CPU 负责 allocator、冻结索引与 oracle。
- 真实资产来自 SM3-C Top-K/MTP baseline：Prompt0、预测1..17、写入 Memory0..16。帧17新 Memory 未保存，未声称验证其写入/后续复用；mask16虽存在但本 Trace 内没有达到压缩边界。
- GPU Timestamp 为 ALL_COMMANDS 下 dispatch 与随后的 barrier 区间，不是单独 kernel 或单独 barrier 时间。period=156.25ns、validBits=64。Host wait 不是纯 queue stall；上传记录是 Host 包围 staging/copy/fence 的区间。未单独获得 GPU transfer/barrier 成本。
- wall 是一个17预测 Epoch 的累计时间，包含 Pool Host backing 初始化、新帧上传、索引/元数据、迁移、读取、位置、管理和关闭；不含持久 Context/Buffer/Pipeline 初始化、验证读回、CSV落盘和最后局部对象析构。正式样本关闭逐元素验证，先由相同版本正确性门槛验证。
- index_ms/allocator_ms/upload_ms 只覆盖各自明确埋点，并非完整互斥成本分解；其余成本保留在 wall。GPU 时间与 Host wait 重叠，不能相加为 wall。
- 固定容量32MiB feature pool，output64MiB、metadata4MiB、spatial1MiB、temporal1792B。性能 readback 只有4B占位；正确性/容量测试使用64MiB读回。不能把这两类总分配数字直接相减解释算法收益。
- 没有实测 LPDDR 流量、DRAM 带宽、cache miss 或物理连续性。本框架没有这些有效计数，不意味着芯片不支持。逻辑 Token/字节不是 DRAM 计数。
- 电池服务原始温度和USB供电记录见本地状态日志；频率未锁定、无 GPU 频率和 SoC 温度采样。轮转顺序用于降低偏差，不能消除 DVFS/后台干扰。
- 深度2是同一预测内两个真实提交/Fence，第二提交保留旧块并执行GPU copy；不是多个预测重叠流水线。timeline仅查询支持，未启用。
'''
(H/'SM4B_PERFORMANCE_REPORT.md').write_text('''# SM4-B 正式性能报告

日期：2026-11-29。最终公平运行：`'''+reg['final_profile']+'''`。所有时间单位ms；历史P2A/P2B/GPU数据均未参与比值。

## 正式基线

B0完整历史、B1滚动Dense、B2 Union Strict均复用一次构建的索引，并仅上传所选原始ID；共同Gather/Position shader、输出、输入Token与提交方式相同。B1/B2退休规则相同。独立CASM目标有效编译选项为-O2，保留-g；不改其他模型目标。

每配置预热3个生命周期，6种排列各10次，共每策略180次、每基线60次。单算子在t7/12/17、各4层分别相同排程，共4320条；其metadata准备在单算子计时外，完整生命周期包含metadata成本。B3只有正确性数据，无正式四方性能结论。

'''+table(perf,list(perf[0]))+'''
## 摊销分析

以下为中位数的描述性差值，不是逐样本因果分解或显著性检验。GPU读取节省若不足以覆盖迁移，不声称GPU侧已摊销；wall比值独立解释，不能将CPU/上传变化称为GPU访存加速。

'''+table(attribution,list(attribution[0]))+'\n'+conclusion+'''

本轮公平样本中两策略均未表现出生命周期净加速，GPU读取节省也未覆盖压缩迁移。该结论限定本实现、Trace和采样环境，不推断Union在其他负载上必然无效。
## GPU索引与存储格式补充实验

GPU索引为单工作组分块稳定scan，输出并集和四层Strict offsets。起点Mask已在GPU：CPU方案计入Mask D2H/同步、CPU构建、metadata上传及分配；GPU方案计入scan、计数D2H/同步和目标分配。全索引oracle读回在计时外；固定81940B索引workspace、1MiB通用结果Buffer及2MiB Host allocator另计。这是index-ready微实验，未将GPU索引接入完整反馈闭环，不能据此宣称完整生命周期更快。

'''+table([dict(policy=r['policy'],path=r['path'],N=r['samples'],wall_P50=num(r['wall_ms_p50']),wall_P90=num(r['wall_ms_p90']),GPU_index_P50=num(r['gpu_index_ms_p50'])) for r in idx],['policy','path','N','wall_P50','wall_P90','GPU_index_P50'])+'''
BF16Bits四路补充比较为每策略B1/B2×FP32/BF16Bits，每配置先逐位校验、预热2次，再4轮交替各3次，N=12/配置。它是补充采样，不冒充正式60次协议。FP32/BF16Bits使用同一支持双格式的shader、相同Token、输出FP32与提交边界。CPU打包成本包含wall；GPU编码/解码另外验证，未声称在生命周期上传路径中已经采用GPU编码。

'''+table([dict(policy=r['policy'],baseline=r['baseline'],bytes=r['storage_bytes'],N=r['samples'],wall_P50=num(r['wall_ms_p50']),wall_P90=num(r['wall_ms_p90']),gather_P50=num(r['gather_gpu_ms_p50'])) for r in storage],['policy','baseline','bytes','N','wall_P50','wall_P90','gather_P50'])+common,encoding='utf-8')
caps=[r for r in cap if r['status']=='PASS' and r['depth']=='1'];ct=[]
for r in caps:ct.append(dict(policy=r['policy'],baseline='B'+r['baseline'],storage_bytes=r['storage_bytes'],min_pages=r['pages'],VkBuffer_bytes=r['bytes'],Vk_allocate_request=r['feature_allocate_request'],Host_backing=r['host_backing'],peak_payload=r['peak_payload'],peak_occupied=r['peak_occupied']))
(H/'SM4B_MEMORY_CAPACITY_REPORT.md').write_text('''# SM4-B 实际容量报告

4096B页、统一feature arena、first-fit。先PC穷举1..8192页的完整分配轨迹，再在GPU验证每个候选最小容量通过、少一页OOM；Top-K/MTP、B0/B1/B2、FP32/BF16Bits及深度1/2，共24组边界、48次真机trial。此结论限定固定完成观察点/分配策略/Trace，不是所有allocator的全局最优。

`capacity_oracle.csv`记录穷举与单调性；`final_results/capacity_trials.csv`记录真实GPU结果，trial逐帧日志也已回传。深度1/2的边界相同；不代表任意多帧并行不增加容量。

'''+table(ct,list(ct[0]))+'''
Top-K FP32：B1 8388608B → B2 7983104B，feature capacity降低4.834%；MTP：B1 8388608B → B2 9424896B，反而增加12.354%。原因是初始化Dense和五个目标迁移的双份存活。历史淘汰与Union收益必须分开；B0→B1主要来自淘汰。

## 总内存与重复持有

表中Host backing是真实Native vector预分配，与GPU feature arena同容量，不能忽略。每次读取的CPU metadata、Selection向量、frames/map、约18.25MiB完整Trace/位置/Mask输入、ArkTS/HTTP及驱动内部内存另计。离线fixture仍持有完整CPU输入历史，不能据此声称完整Predictor已经消除重复缓存。

实际Vulkan请求：feature为表内数值；metadata4194304B、output67108864B、spatial1048576B、temporal1792B；性能readback4B，正确性/容量readback67108864B。一次最多一份staging，最大1048576B（BF16新feature512KiB，但空间位置初始化仍需1MiB）。Buffer请求由设备实际日志记录，非GPU物理占用计数；额外驱动分配未知。

`peak_payload`是有效feature字节，`peak_occupied`含页内损耗及迁移双份；预分配arena容量与活跃占页不同。Selection metadata峰值见逐样本CSV，4MiB metadata Buffer未按payload动态缩容。进程RSS/累计HWM见`process_memory_observations.csv`；HWM跨任务累计，RSS取样在生命周期结束，不能当成每配置独立峰值。

BF16Bits feature容量约减半，但页取整、metadata和通用workspace不会减半。它保存同样BF16舍入后的feature，GPU用uint32打包/解包，不启用BF16/FP16算术。未以格式收益冒充Union收益。
'''+common,encoding='utf-8')
(H/'SM4B_VULKAN_ACCEPTANCE_REPORT.md').write_text('''# SM4-B Vulkan 生命周期验收报告

日期：2026-11-29。范围仅隔离Memory子系统，完成后暂停，SM4-C未执行。

## 正确性、安全与证据

- 最终正确性运行 `'''+reg['final_correct']+'''`：Top-K/MTP×B0/B1/B2/B3×深度1/2，共16组、6272次读取。Native检查Token数/原ID/顺序、FP32 feature位模式、空间及动态时间位置全部一致；独立脚本核验写入0..16、mask冻结、退休和压缩发布顺序及算子覆盖。
- 真实GPU arena跨预测帧保留；新帧上传、完整读取、freeze、一次索引构建、迁移、重复稀疏读取、退休、Fence回收及复用形成连续Trace。
- Recording retain、submitted Fence和Host frames table所有权分别处理。目标构建完成前不发布；旧块保留到主Fence成功及正确性oracle完成。目标失败由回滚guard回收；旧状态保持有效。深度2另一个提交持有旧块，延迟释放到第二Fence确认。
- 故障CSV8项通过：错误Epoch、迁移提交后回滚、目标过期、旧GPU内容保留、OOM不发布、取消录制lease、过期generation、Epoch双提交排空。容量不足trial按预期OOM，不等于GPU执行错误。
- 两策略各17帧feature与64个边界值的GPU BF16 RNE/打包/解包通过；32组真实mask的GPU Union/Strict与CPU一致。输入/输出验证不依赖GPU历史结果当reference。

## 当前部署选择

首个SM4-C单图集成继续保留FP32 + CPU预计算索引作为正确性控制，并并行保留B1；不是宣布它速度最优。BF16Bits已经通过语义验证且容量更省，可作为独立存储开关，按补充采样评估延迟代价。GPU scan只在索引ready边界验证，尚不能替代完整生命周期CPU索引。B2本轮没有净加速，不应因既定主候选身份排除B1的负面性能对照。

## 七个验收问题

1. 跨帧GPU常驻Memory：是，限本轮离线Trace子系统；不是完整模型在线推理。
2. 生命周期与异步回收：覆盖的深度1/2、事务故障及Epoch排空通过；跨预测重叠调度尚未验证。
3. Union降低实际读取耗时：以性能报告新样本为准，不预设正收益，不用Host wall替代GPU读取时间。
4. 迁移摊销：分别给出Gather差额、迁移GPU成本与完整wall；不能将单次Gather比值外推生命周期或完整模型。
5. 分配容量：Top-K小幅降低，MTP增加；保留负面结果。Host backing及通用workspace均未隐藏。
6. 存储/索引：BF16Bits语义通过且feature容量约减半；是否采用按补充采样决定。CPU索引是完整生命周期已验证路径，GPU索引目前仅index-ready补充实验，不作为闭环已完成。
7. SM4-C条件：具备提交审核、进入单图Strict输入集成的工程基础；尚无完整Attention/在线闭环或设备性能收益保证。由用户批准后才实施。

## 失败、修正及版本纪律

原始missing SPIR-V、stale HAP、应用拒绝硬链接以及编译失败日志均保留。硬链接问题改为只读引用资产目录，未修改原始输入。O0诊断版本、旧提前退休版本、Dense重复扫描/完整身份表版本均保留但不作最终加速比分母。最终公平版两组均一次预计算索引，并上传相同数量的所选原ID。

性能360样本、单算子4320样本、GPU/CPU索引3840样本、格式对照96样本、容量48个trial均在`final_results/`。源码/Shader/SPIR-V、job配置、日志、原始CSV和输入资产哈希本地保存；历史CPU/K01基线不改、不push。

数值oracle在GPU读回时逐元素运行并以异常终止失败组；生命周期大向量并未逐次另存完整二进制。保留其检查CSV/事件/原始时间记录和可重建输入；先前76例完整GPU二进制仍在原目录。此边界不伪装为新增所有生命周期原始向量存档。

复现：按`SM4B_REPRODUCTION.md`，先correct门槛再followup；`lifecycle_run_registry.json`指向最终原始目录。SHA-256清单核验后再审核。
'''+common,encoding='utf-8')
print('Wrote three SM4-B reports')
