# QK/PV执行成本模型

模型来自原slm=0实际分支，数值表见analysis/execution_cost_model.csv。不是编译后ISA或DRAM计数。

QK：A=Q[M,K]，B=K[N,K]，转置B；PV：A=P[M,K]，B=V[K,N]。每线程累积4×4输出（四个vec4寄存器累加器），每K迭代16个标量MAC等价，local8×8，一个完整WG输出32×32。QK与PV交换N/K，故2MNK与4(MK+NK+MN)相同，但QK写大Score、PV读大Score，读写比例相反。

Top-K QK有36992组，PV1024组；归约长度256对9240。不能由更多组直接断言占用率更高/更低，缺少Occupancy与发射计数。标量累加依赖沿K存在，16个输出链相互独立；这是源码依赖图，硬件调度未知。

每K源码A调用4次buffer_ld4并各抽一个分量。QK B同样4次vec4加载/抽取；PV N%4==0时B只有1次完整vec4加载。因此源码调用比8:5，但编译器可标量化/合并、cache可复用，不能按128B/80B直接当DRAM流量。表同时给出vec4全宽估算、真正使用分量字节和数学最小字节，均非硬件实际。

QK同一thread的4个B行相隔K×4B，邻x lane访问不同key行（Top-K跨1024B），相邻K迭代又复用同vec4的不同分量；PV邻x lane取相邻16B向量，B读取连续。A在同local-y的8个x lane间重复，B在8个local-y之间重复；跨WG的行/列tile再次复用。无shared时这些复用依赖寄存器、编译器和未量化cache，不能假设每次都到DRAM。

输出写入四行、每行四列连续；QK输出151388160B，PV4194304B。QK额外scale乘法约MN，不足以单独解释4.5倍差异。MTP最后列tile有边界冗余，表按ceil(N/4)计；inactive线程在slm=0提前返回，不能把全部启动线程都计成有效计算。SLM路径要集体过barrier，边界成本另计。

需要同Shape GEMM、等FLOPs形状扫描、访存地址对照与调度实验区分因素，不把上述模型当成性能根因的最终证明。
