from pathlib import Path
import json,csv,hashlib,subprocess
H=Path(__file__).resolve().parent;R=H.parents[1]
items=[('GPU_FINE_PROFILING_VALIDATION_REPORT.md','fixed_attention_and_dynamic_cross_replay','scope-qualified GPU timestamps'),('HISTORICAL_RESULTS_ERRATA.md','errata','scope and logical bytes corrections'),('experiments/GPU_21_GRAPH_REPORT.md','fixed_graphs','18 execution outputs, not18 numerical passes'),('pc/structured_memory/P0_ACCEPTANCE_REPORT.md','PC_full_model','PC18frame trace; not phone performance'),('pc/structured_memory/P1_ACCEPTANCE_REPORT.md','PC_full_model_and_attention','changed selection quality; not GPU pipeline'),('pc/structured_memory/P2A_ACCEPTANCE_REPORT.md','synthetic_microbenchmark','256D not raw64D; confounded mapping'),('pc/structured_memory/P2B_PATH_REVIEW_REPORT.md','theoretical','FLOPs growth not latency'),('pc/structured_memory/flash_attention/phase3_1/P3_1_CONTROLLED_PERFORMANCE_REPORT.md','dynamic_cross_replay','two cases C0 negative; no single-factor attribution'),('pc/structured_memory_v2/SM3A_ACCEPTANCE_REPORT.md','PC_theory_and_replay','not GPU'),('pc/structured_memory_v2/SM3B_IMPLEMENTATION_REPORT.md','PC_memory_lifecycle','simulated fence'),('pc/structured_memory_v2/SM3C_ACCEPTANCE_REPORT.md','PC_full_model','Strict semantic passes; Segment negative'),('pc/structured_memory_v2/SM4A_NATIVE_IMPLEMENTATION_REPORT.md','PC_native','not device speed'),('pc/structured_memory_v2/vulkan/SM4B_VULKAN_ACCEPTANCE_REPORT.md','GPU_memory_trace','not Attention; 0..16 writes/predict1..17'),('pc/structured_memory_v2/vulkan/SM4B_PERFORMANCE_REPORT.md','GPU_memory_trace','fresh fair B1/B2 negative lifecycle speed')]
rows=[]
for path,scope,limit in items:
 p=R/path;text=p.read_text(encoding='utf-8-sig');rows.append(dict(path=path,scope=scope,limitation=limit,bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),title=text.splitlines()[0]));(H/'snapshots'/'history').mkdir(exist_ok=True);(H/'snapshots'/'history'/p.name).write_text(text,encoding='utf-8')
with (H/'historical_evidence_index.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for name,args in dict(status=['status','--short'],branches=['branch','-avv'],tags=['tag','-n'],head=['rev-parse','HEAD']).items():(H/f'git_{name}.txt').write_text(subprocess.check_output(['git',*args],cwd=R,text=True))
sha={}
for p in (R/'pc/checkpoints').glob('*.pt'):sha[str(p.relative_to(R))]=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
for j in json.loads((H/'jobs_smoke.json').read_text())['jobs']:
 folder=Path(j['source'])
 for p in folder.iterdir():
  if p.is_file() and p.name in j['files']:sha[str(p.relative_to(R))]=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
(H/'model_input_sha256.json').write_text(json.dumps(sha,indent=2))
(H/'P4_A_HISTORICAL_AUDIT.md').write_text('''# P4-A 历史与源码审计

本检查点只做P4-A/B。证据索引见historical_evidence_index.csv，原文快照与哈希保存；历史数据不作新比值分母。当前HEAD/K01为1307c725674171579ef45dee0ff87b2fe2d2c18a，CPU tag对应5d3d33de0d157ca4587f99bfacf06735bb109afc。工作区原有大量未提交成果，已记录status；不commit/push、不改写Tag。

## 范围分类

1. 完整模型：P0/P1/SM3-C为PC/CUDA18帧闭环；不是Mate80 GPU端到端基线。SM3-C Strict通过、Gray/Binary Segment失败需保留。
2. 固定Attention：21图GPU实验、fine G0。18完整输出不等于18精度通过；K01严格通过，K07/steady仅诊断。
3. 动态Cross Replay：fine E0/24 cases以及P3.1两case；仅Cross SDPA、输出投影及必要layout，不含完整四层SMR闭环。
4. Memory Trace：SM4-B，同池跨预测、读取/位置/迁移/回收；不是SDPA或模型总时间。
5. 合成微基准：P2-A 256维Gather/Pack，不能当作原64维Memory，也非仅访问粒度单变量。
6. 理论：P2-B/Shape FLOPs与逻辑字节；不是硬件DRAM计数。

旧90.7%是Host submit/wait集合，fine的80.86–93.13%才是所述固定图GPU Timestamp，动态99%分母更小；不跨范围相除。SM4-B无生命周期净加速、C0慢约50%均保留，不以负结果否定整个方法族。

## 实际实现与保护

ncnn诊断库版本20261020。P4只复制command.cpp并链接原静态库，覆盖其同ABI命令记录对象；保留原shader编译选项、原Pipeline、算术和barrier。-Bsymbolic/hidden隔离同进程其他ncnn库。原command.h/class布局未改。逐Dispatch根据实际pipeline指针对应SDPA/Softmax公开成员登记名称，未知路径必须失败，不按序号猜测。

FP32，packing=false，fp16 packed/storage/arithmetic/uniform=false，非cooperative/Flash。SDPA QK/PV local8×8，4×4输出tile，K展开8。use_shader_local_memory默认true；静态shared数组2×8×9×vec4=2304B。默认编译定义与选项源文件仍需同runtime记录联合解释，不冒充ISA寄存器/实际带宽。

原始SMR源sam2_base.py 1265–1293附近在64维Memory选择后投影，最近4096 Key的Score做归一化、query mean再Top-K/MTP，FIFO上限5；本轮Replay已消费历史同Mask，不运行Selector、MemoryEncoder或新的反馈。

## 环境与资产

新鲜设备名、driver/api、timestamp位数/period、输入布局/elempack由fine-probe与runtime CSV记录；SoC仅沿用交接9020，若本轮系统参数未暴露，不写作新鲜参数确认。模型/输入及参考SHA见model_input_sha256.json；不重新导出模型、不改权重。构建与原始失败日志均保留。手机端运行结果以新run为准，不能由构建成功推断执行成功。
''',encoding='utf-8')
print('Historical audit and hashes saved',len(rows))
