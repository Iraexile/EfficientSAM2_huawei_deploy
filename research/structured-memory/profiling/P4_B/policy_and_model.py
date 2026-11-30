from pathlib import Path
import csv,json,math,hashlib
H=Path(__file__).resolve().parent;R=H.parents[2];S=R/'pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/src/src';out=H/'analysis';out.mkdir(exist_ok=True)
rows=[]
for name,nk in [('topk_f7_l0',9240),('mtp_f7_l1',14767)]:
 for operation,M,N,K,T in [('QK',4096,nk,256,1),('PV',4096,256,nk,0)]:
  tx=math.ceil(N/4);ty=math.ceil(M/4);active=tx*ty;gx=math.ceil(tx/8);gy=math.ceil(ty/8);mac=active*16*K;vlA=active*K*4;vlB=active*K*(4 if T else 1)
  rows.append(dict(case=name,operation=operation,M=M,N=N,K=K,transB=T,workgroups=gx*gy,groups=f'{gx}x{gy}x1',launched_threads=gx*gy*64,active_threads=active,inactive_threads=gx*gy*64-active,thread_output_tile='4x4',output_elements_per_full_group=1024,loop_iterations=K,scalar_MAC_equivalents=mac,theoretical_FLOPs=2*M*N*K,boundary_extra_MAC=mac-M*N*K,source_vec4_load_calls_A=vlA,source_vec4_load_calls_B=vlB,source_vec4_bytes=(vlA+vlB)*16,component_use_bytes=active*K*8*4,logical_min_read_bytes=4*(M*K+N*K),logical_min_write_bytes=4*M*N,logical_min_total_bytes=4*(M*K+N*K+M*N),A_row_stride_bytes=K*4,B_neighbor_key_stride_bytes=K*4 if T else 16,explicit_shared_bytes=0,shader_barriers=0,hardware_DRAM_bytes='N/A',compiled_load_instructions='N/A'))
with (out/'execution_cost_model.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
paths=['gpu.cpp','net.cpp','option.h','option.cpp','pipeline.cpp','pipelinecache.cpp','layer/vulkan/sdpa_vulkan.cpp','layer/vulkan/gemm_vulkan.cpp','layer/vulkan/shader/sdpa_cross.comp'];(out/'policy_source_hashes.json').write_text(json.dumps({str(S/p):hashlib.file_digest((S/p).open('rb'),'sha256').hexdigest() for p in paths},indent=2))
(H/'P4_NCNN_SLM_POLICY_AUDIT.md').write_text('''# ncnn SLM运行策略溯源

只读20261020来源源码、诊断库生成版本1.0.20261127；未修改原库/模型。精确文件SHA见analysis/policy_source_hashes.json。

## 为何本机prefer-slm=0

gpu.cpp resolve_prefer_shader_local_memory：初值false；CPU直接返回；仅discrete GPU或Apple vendor0x106b置true；其他设备保留false。Maleoon本轮deviceType按新caps记录，vendor6629不是Apple。该函数没有Maleoon名称、华为vendor特例或已知缺陷开关。故这是通用保守默认策略，不是由该函数证明的Maleoon缺陷规避，也不是硬件不支持Shared Memory。其他bug_*判断需分别看其vendor/driver条件，不能混为SLM政策。

Option构造默认use_shader_local_memory=true，但Net::load_param的文本和二进制路径会按prefer结果将其覆盖false（net.cpp1599/2010附近）。因此在load_param之前设true不足以保证启用。gpu.cpp compile_spirv_module仅在该选项为true时定义NCNN_shader_local_memory=1。sdpa_cross.comp的shared/unroll分支以此为条件；不是函数名里的cross代表不同架构。

## Pipeline/Cache与公开配置

pipeline.cpp create(shader_type,opt,...)把完整Option交给PipelineCache；pipelinecache.cpp get_opt_bits将SLM放在bit11，shader类型、opt bits、local size、subgroup和specialization摘要进入key。不同SLM选项应命中不同artifact，不以同名Shader推断同分支。

公开C++ Option字段可供独立Layer/Pipeline::create使用。本轮只给独立sdpa_cross Pipeline传入局部Option(true)，其余Net、Shader及基线不变；用独立编译定义和数值对拍验证。理论上Net的public opt可在load_param之后、load_model/Pipeline创建之前设置，但会影响该Net所有使用该选项的层；本轮不这样全局启用，也不把它推荐为未经验证的生产开关。Pipeline创建后只改Option不会自动重建旧Pipeline；必须重新create并保证引用生命周期。

原sdpa_cross SLM分支同时引入2304B显式shared、K展开8、两次/整tile的barrier及tail处理，并改变边界线程路径。即使诊断更快，只能归因于整个分支。源码标明的shared并非ISA spill/寄存器占用实测。

## 能力与风险

本轮初始标定实际maxSharedMemory=32768B，所需2304B；local8×8=64不超过已测512 invocations。控制barrier与workgroup shared是Vulkan Compute核心语义，但资源足够仍不等于此具体Shader在驱动上正确，必须经过共享归约和SLM实际对拍。最终通过/失败看真机原始CSV，编译成功不算通过。
''',encoding='utf-8')
(H/'P4_QK_PV_EXECUTION_ANALYSIS.md').write_text('''# QK/PV执行成本模型

模型来自原slm=0实际分支，数值表见analysis/execution_cost_model.csv。不是编译后ISA或DRAM计数。

QK：A=Q[M,K]，B=K[N,K]，转置B；PV：A=P[M,K]，B=V[K,N]。每线程累积4×4输出（四个vec4寄存器累加器），每K迭代16个标量MAC等价，local8×8，一个完整WG输出32×32。QK与PV交换N/K，故2MNK与4(MK+NK+MN)相同，但QK写大Score、PV读大Score，读写比例相反。

Top-K QK有36992组，PV1024组；归约长度256对9240。不能由更多组直接断言占用率更高/更低，缺少Occupancy与发射计数。标量累加依赖沿K存在，16个输出链相互独立；这是源码依赖图，硬件调度未知。

每K源码A调用4次buffer_ld4并各抽一个分量。QK B同样4次vec4加载/抽取；PV N%4==0时B只有1次完整vec4加载。因此源码调用比8:5，但编译器可标量化/合并、cache可复用，不能按128B/80B直接当DRAM流量。表同时给出vec4全宽估算、真正使用分量字节和数学最小字节，均非硬件实际。

QK同一thread的4个B行相隔K×4B，邻x lane访问不同key行（Top-K跨1024B），相邻K迭代又复用同vec4的不同分量；PV邻x lane取相邻16B向量，B读取连续。A在同local-y的8个x lane间重复，B在8个local-y之间重复；跨WG的行/列tile再次复用。无shared时这些复用依赖寄存器、编译器和未量化cache，不能假设每次都到DRAM。

输出写入四行、每行四列连续；QK输出151388160B，PV4194304B。QK额外scale乘法约MN，不足以单独解释4.5倍差异。MTP最后列tile有边界冗余，表按ceil(N/4)计；inactive线程在slm=0提前返回，不能把全部启动线程都计成有效计算。SLM路径要集体过barrier，边界成本另计。

需要同Shape GEMM、等FLOPs形状扫描、访存地址对照与调度实验区分因素，不把上述模型当成性能根因的最终证明。
''',encoding='utf-8');print('Policy and source cost model written')
