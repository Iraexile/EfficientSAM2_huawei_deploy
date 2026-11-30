from pathlib import Path
import csv,json,sys,hashlib,difflib
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[1];T=H/'results'
def read(p):return list(csv.DictReader(p.open(encoding='utf-8')))
def md(rows,cols):return '| '+' | '.join(cols)+' |\n|'+'|'.join('---' for _ in cols)+'|\n'+'\n'.join('| '+' | '.join(str(r.get(c,'')) for c in cols)+' |' for r in rows)+'\n'
d=read(T/'dispatch_table.csv');p=read(T/'profiling_perturbation.csv');e=read(T/'empty_query_samples.csv');c=read(T/'correctness.csv');s=json.loads((T/'summary.json').read_text());assert s['cases']==25
dynamic=[r for r in d if 'dynamic_' in r['case']];fixed=[r for r in d if 'memattn_k01' in r['case']]
agg=[]
for name in sorted({r['case'] for r in dynamic}):
 rr=[r for r in dynamic if r['case']==name];qk=next(r for r in rr if r['dispatch']=='0');pv=next(r for r in rr if r['dispatch']=='5');soft=sum(float(r['P50']) for r in rr if 1<=int(r['dispatch'])<=4)
 agg.append(dict(case=name,QK_ms=round(float(qk['P50']),3),Softmax_four_median_sum_ms=round(soft,3),PV_ms=round(float(pv['P50']),3),QK_share=round(float(qk['time_share_percent']),3),PV_share=round(float(pv['time_share_percent']),3),QK_GFLOPs_s=round(float(qk['effective_GFLOPs_s']),3),PV_GFLOPs_s=round(float(pv['effective_GFLOPs_s']),3)))
with (T/'case_components.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(agg[0]));w.writeheader();w.writerows(agg)
qshares=[float(r['time_share_percent']) for r in dynamic if r['dispatch']=='0'];softshares=[sum(float(r['time_share_percent']) for r in dynamic if r['case']==n and 1<=int(r['dispatch'])<=4) for n in {r['case'] for r in dynamic}]
empty=np.array([float(r['gpu_ms']) for r in e]);pert=[float(r['delta_percent']) for r in p];ci_width=[float(r['median_CI95_high'])-float(r['median_CI95_low']) for r in dynamic]
key=f'动态QK占SDPA外层GPU区间 {min(qshares):.2f}%–{max(qshares):.2f}%；四段Softmax合计 {min(softshares):.2f}%–{max(softshares):.2f}%。'
body='''# P4-B SDPA逐Dispatch性能报告（第一检查点）

## 结果与范围

24/24真实动态Cross Replay和K01固定Memory Attention通过原严格阈值。不是完整动态Memory Attention，也不是视频端到端；K07/steady未作为正确性通过基线。原始资产、权重和SMR选择未改。

'''+key+'''

六次实际Dispatch映射：1 QK并写出完整Score，2 reduce_max，3 exp(score-max)原位更新，4 reduce_sum，5除sum归一化原位更新，6 PV。没有独立Score物化复制Kernel；QK写Score、PV读Score的成本无法从它们的计时中单独剥离。

'''+md(agg,list(agg[0]))+'''
表中Softmax列为四个Dispatch中位数的和，仅描述分解，不称为独立组合路径实测；逐样本真实总区间见fine_samples与dispatch_samples，不以中位数相加构造模型延迟。

## 真实执行分支与历史更正

本机prefer-slm=0，Net::load_param会将use_shader_local_memory置false；本轮P4_OPTIONS明确记录slm=0。由gpu.cpp的编译define和sdpa_cross.comp条件分支可知，实际QK/PV保留4×4输出tile、local8×8，但走逐K循环，不启用shared数组/展开8分支。**实际shader shared=0、内部barrier=0**。源码条件分支中2×8×9×vec4=2304B数组和K展开8存在，却不是当前执行路径。不能沿用历史“本机SDPA已用Shared Memory”的表述。

Softmax也未使用shared/subgroup归约：真实dims3、axis=-1→2时，每个有效归约输出线程串行遍历w=Nk；exp/div是逐元素。实际local（可为4×4×4）、group、推送常量、elempack、cstep、binding offset/capacity完整列在runtime_dispatch_inventory.csv。设备报告名义subgroup64，未强制设置每条pipeline subgroup，不把名义值当作每条shader的硬件实测。

## 计时机制与提交边界

隔离command_p4.cpp替代原静态库同ABI命令记录对象，原源码/库/Shader只读；未改class布局、数学或Barrier。按实际Pipeline指针登记名称（QK/PV和四个Softmax成员），未知名称/非6次Dispatch直接失败。command_p4.diff与源码哈希用于核查。

每条Dispatch3个Compute-stage Timestamp：输入资源barrier之前、实际dispatch之前、dispatch之后。后两者是dispatch GPU区间；前一段包含资源barrier、binding/push及query开销，**不是纯barrier时间**。外层仍使用原layer前后query和原层submit_and_wait；没有逐Dispatch提交。控制模式仅关闭内部query，保留相同Host metadata采集；共同query pool容量128，reset在外层query0前。

Timestamp period156.25ns，有效64bit；来自本轮每job设备信息。小于64bit按mod回绕；64bit回绕显式拒绝，不静默出错，本轮未观察回绕。CPU submit/wait和GPU时间重叠，不可相加。正式采样没有中间读回，前两次独立正确性后，两次/模式预热，再5个BAAB块、每模式10次实测。每个Dispatch N=10，均值/标准差/P50/P90及五个块成对重采样的95%描述性区间保留；小样本和DVFS下区间不等于硬件因果证明。

复制的旧UI和stdout初始化header仍可能写14次旧协议；实际循环为26次，以fine_modes.csv、实际iteration0..25及独立计数为准，不照抄旧静态说明。空Query循环保留14次，按新phase映射其中8次为measured，N单独报告。源级显式shared=0不等同于ISA spill/寄存器或物理LDS统计。

'''+f'空Query对N={len(empty)}，P50={np.median(empty):.6f}ms，P90={np.percentile(empty,90):.6f}ms。各SDPA插桩相对控制P50变化范围 {min(pert):.3f}%–{max(pert):.3f}%，逐层明细见profiling_perturbation.csv。空对只用于扰动参考，不从各段耗时强行减去，也不是Kernel时间。\n\n'+'''
## 工作量与证据边界

QK/PV FLOPs=2MNKB（1 MAC=2 FLOPs），不含scale/exp/比较/除法。Softmax FLOPs标N/A，不能把exp当作一次FMA。逻辑最小字节由实际Shape推导；原始shader可能多次发起逻辑读取，cache行为未知。表中GFLOPs/s是算法有效吞吐，逻辑字节不是DRAM计数，未构造实测DRAM Roofline。

当前仅证实QK是主要时间位置、同算量QK/PV时间不同。计算吞吐、数据复用、线程映射、score读写、调度或同步各自原因仍需P4-C/D/E；不基于本报告宣布compute-bound/memory-bound，不开展Kernel消融。

## 失败与恢复

初始插桩对可选空Buffer取offset造成SIGSEGV，已保护空值；Query API要求vector覆盖first+count且在first偏移写入，已按22元素/offset4修正。MTP smoke因零字节stderr无Content-Length导致回传异常，Native本身正确成功，已修复服务并在24例完整轮次重测。所有失败日志保留，不算GPU不支持。首次Ability启动无请求，第二次启动正常；没有凭初次launch成功声称计算完成。
'''
(H/'P4_SDPA_DISPATCH_PROFILING_REPORT.md').write_text(body,encoding='utf-8')
(H/'P4_EXECUTIVE_SUMMARY.md').write_text('''# P4第一检查点验收摘要

完成P4-A/B，暂停等待审核，不进入C/D/E或后续优化。

'''+key+'''

最重要的新发现是实际SLM关闭，历史Shared Memory描述混淆了条件源码和本设备执行分支。报告有新鲜runtime选项、Pipeline映射、逐Dispatch Timestamp、严格输出对拍和控制模式扰动；不能用它推断Maleoon芯片没有shared能力。

动态24例和K01共25个case、32个SDPA实例。每实例6段、每段10个正式样本；K01和动态范围分开。阈值atol=rtol=1e-4，NaN/Inf单列，未放宽。原始模型、CPU/K01历史和vendor保持不变，无commit/push。

优先建议下一检查点对真实QK/PV Shape做同设备GEMM标定，并检验实际scalar分支和访存/调度假设。不能因为QK占比高就提前选CASM、FlashAttention或Query Sparsity；这些方向仍待实测归因。

文件：P4_A_HISTORICAL_AUDIT.md、P4_SDPA_DISPATCH_PROFILING_REPORT.md、results/*.csv、figures/、device_results/、源码diff、资产哈希及本地恢复包。后续七份C–I报告和相关图表明确待执行，不生成空报告冒充完成。
''',encoding='utf-8')
(H/'P4_REPRODUCTION.md').write_text('''# P4-A/B复现

在现有完整本地工程和SDK环境复现。不要重跑prepare_checkpoint1.py，它是一次性初始生成器；最终源码已有后续修复，以native/当前文件为准。构建entry独立p4_probe（仅ARM64），确认BUILD SUCCESSFUL才安装。原ncnn库仍链接gpu_fine_profile版本，另编译command_p4.cpp同ABI覆盖对象；ABI头和Vendor Shader不改。

启动server.py绑定127.0.0.1:8719；hdc rport tcp:8719 tcp:8719。set_jobs.py smoke后启动P4ProfileAbility，先核验两次正确性与6个Pipeline；通过后set_jobs.py full重新启动。任务结束前不得改jobs.json。新复现保存旧results/后使用新run。

最终分析：analyze_dispatch.py <full-run> <smoke-run/p4_memattn_k01>，然后report_checkpoint1.py、plot_checkpoint1.py、package_checkpoint1.py。原始参考路径由jobs与资产manifest锁定。构建SDK命令与失败日志在本目录；签名配置不收入恢复包。

本地恢复包只含P4代码、证据及结果，依赖本地原始模型/SDK/静态库，非全项目镜像。原始输入权重和库用SHA锁定，不因打包删除或修改。图表绘图库在plot_deps项目隔离目录；requirements/安装日志保存，未改系统Python。
''',encoding='utf-8')
orig=R/'pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/src/src/command.cpp';new=H/'native/command_p4.cpp'
(H/'native/command_p4.diff').write_text(''.join(difflib.unified_diff(orig.read_text().splitlines(True),new.read_text().splitlines(True),fromfile='original_command.cpp',tofile='isolated_command_p4.cpp')),encoding='utf-8')
print('P4 checkpoint reports generated')
