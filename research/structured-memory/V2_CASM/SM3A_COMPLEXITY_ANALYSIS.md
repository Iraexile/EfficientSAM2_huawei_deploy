# SM3-A 复杂度与成本模型

设T=4096，L=4，n=|U|，m=sum|S_l|，k<=15，通道C=64。signature与counting布局构建O(LT+T+k)，前缀表O(k)，feature迁移O(nC)，Token ID表O(n)。Strict Order逆表构建O(T+n)，每层按原ID扫描O(T)并重排选中feature O(|S_l|C)；Permuted读取O(R_l+|S_l|C)，投影/RoPE/Attention的数学工作量不因布局改变。按窗口分桶亦为O(T)，没有窗口扩张。

Held–Karp以外部0为固定起终点，`dp[subset,last]` 为最小汉明距离，O(k²2^k)时间、O(k2^k)空间，原型使用int16代价和int8父节点，k=15时表约1.4MiB（不含Python/NumPy开销）。`graycode_oracle.csv` 的CPU ms含离线DP，重复签名集合缓存该结果，不能当成逐帧在线开销。独立验证脚本对小k暴力枚举并检查全15组最优代价16。

若布局非空签名按g1..gk排列且首尾补0，某层bit的0→1跳变数就是该层连续区间数；总汉明变化数每个区间计入一次开始和一次结束，故 `R=0.5*sum H(g_j,g_j+1)`。全15非零组加0共有16条非零边，每条H>=1，所以R>=8；循环反射Gray序列每边H=1达到8。缺组过滤后Gray跳跃可能非最优；本轮MTP即出现+1区间，不把全组最优推广到任意子集。

## 字节模型与元数据

Dense feature=T*C*4=1MiB/帧；Union feature=n*256 bytes；若空间位置也逐token保存则相应payload再加n*256，实际可共享位置基表，不应重复虚报节省。F的feature=m*256。Signature布局保留原ID需4n bytes，可选sigma需n bytes，16组边界至少17×4 bytes（或15个offset/count=120 bytes）；逐层区间描述符8R bytes；逆表可再加16384 bytes。`layout_comparison.csv`分别列上述可选组件，不能把任一列当作完整实现元数据总额。真实alignment、pool页粒度、驱动分配和cstep padding未测。

`C_original = sum_reads C_gather_read`；`C_CASM = C_build + sum_reads(C_segment_read + C_order_restore + C_metadata)`。仅当平均每次净收益delta>0且观测复用次数r满足 `r*delta > C_build` 才可摊销。C_build包括签名/索引、迁移读写、分配、同步和临时双副本；即使压缩时只读选中n行，也有原始分散访问、Compact写入以及原始缓冲延迟释放成本。若先扫描完整feature则需额外T*256读取，不能隐去。

本P0每帧最多5次稀疏复用；完全观察到退休的帧平均4次。故一次重组的摊销窗口很短；对于warmup结束已接近退休的帧可能仅1次。`pc_build_timing.csv`是Python/NumPy一次构建全部A–F布局的参考时间，不包含feature迁移、GPU同步或手机allocator；它不能判定手机的盈亏。

容量指标分四层：逻辑feature载荷；pool中有效占用；实际VkBuffer容量；进程/系统峰值。`storage_curve.csv`和生命周期图只统计有限epoch活动空间Memory的逻辑feature载荷，未计指针、权重、位置、原Predictor保留的历史字典、临时迁移副本和元数据，因此不是设备峰值下降证据。空间帧离开attention读集合不等于原始完整历史被删除。
