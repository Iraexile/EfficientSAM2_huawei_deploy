# 第二检查点候选计划（未执行，待审核）

仅在P4-A/B获准后进入C/D/E；不先做F消融、SM4-C或结构化记忆新版。

1. 以最终dispatch_table的真实M/N/K、转置与布局生成GEMM标定列表，区分QK长N短K和PV短N长K。先比较相同FP32输入/结果、同计时范围，不借用网络理论峰值。输出投影4096×256×256独立测量。
2. 标定连续/stride/gather逻辑带宽、工作集拐点及归约/提交敏感性。64维原feature与256维投影后K/V分开；不把逻辑字节称DRAM流量。避免两个Shader同时改线程映射造成单变量假象。
3. 查询扩展与实际权限，对DevEco/Vulkan Performance Query/系统Trace给定排查预算；逐项记录未暴露、权限、配置、明确不支持和N/A。不能由一个工具失败推断芯片限制。
4. 将B阶段实测scalar分支与同类负载标定结合，建立证据矩阵及逻辑Roofline；确认缺少真实流量时降低memory-bound置信度。SLM条件分支是否有价值只作为待证假设，不在C/E前自行启用。
5. 不将SM4-B Memory子系统时间与本次Cross时间相加充当完整Attention，不由局部占比推导端到端收益。G/H的原始路径与v1/v2重测仍需单独审核和实际运行。

本阶段仅提出下一步，不产生硬件标定、Roofline、消融、完整动态Attention或Structured Memory重测结果。
