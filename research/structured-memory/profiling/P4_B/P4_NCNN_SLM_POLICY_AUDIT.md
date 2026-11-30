# ncnn SLM运行策略溯源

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
