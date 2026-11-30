# P4-A 历史与源码审计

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

ncnn源码来源为20261020发行源码；实际诊断库ncnn.pc的生成版本为1.0.20261127。其CMake未显式指定NCNN_VERSION时使用构建日期，所以不能将生成的日期字符串误认为另一个源码发行版本；库文件另以SHA锁定。P4只复制command.cpp并链接原静态库，覆盖其同ABI命令记录对象；保留原shader编译选项、原Pipeline、算术和barrier。-Bsymbolic/hidden隔离同进程其他ncnn库。原command.h/class布局未改。逐Dispatch根据实际pipeline指针对应SDPA/Softmax公开成员登记名称，未知路径必须失败，不按序号猜测。

FP32，packing=false，fp16 packed/storage/arithmetic/uniform=false，非cooperative/Flash。SDPA QK/PV local8×8，4×4输出tile。Option默认虽为use_shader_local_memory=true，但本设备prefer-slm=0，Net加载会将其置false；本轮P4_OPTIONS已确认slm=0。因此实际走逐K循环，shared=0、shader barrier=0；K展开8和2304B共享数组仅属于未启用的条件分支。历史报告的本机Shared Memory描述应据此更正，不推断芯片不支持Shared Memory。

原始SMR源sam2_base.py 1265–1293附近在64维Memory选择后投影，最近4096 Key的Score做归一化、query mean再Top-K/MTP，FIFO上限5；本轮Replay已消费历史同Mask，不运行Selector、MemoryEncoder或新的反馈。

## 环境与资产

新鲜设备名、driver/api、timestamp位数/period、输入布局/elempack由fine-probe与runtime CSV记录；SoC仅沿用交接9020，若本轮系统参数未暴露，不写作新鲜参数确认。模型/输入及参考SHA见model_input_sha256.json；不重新导出模型、不改权重。构建与原始失败日志均保留。手机端运行结果以新run为准，不能由构建成功推断执行成功。
