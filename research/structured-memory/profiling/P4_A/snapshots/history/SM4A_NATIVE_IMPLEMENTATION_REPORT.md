# CASM SM4-A Native核心移植与前置验证

2026-11-29。本轮仅PC Native，不连接Mate80；没有将C++模块接入HAP或宣称完整GPU视频推理可用。

## 代码与契约

独立模块位于`native/casm_native.hpp`，无ncnn、Torch或vendor代码依赖。`Handle/BlockPOD/ViewPOD/ContractPOD`采用固定宽度类型；offset/capacity/payload使用uint64字节单位，原ID和Strict物理token offset为uint32。POD表外的vector/map拥有host数据，不可把STL对象原样上传GPU。

Pool用真实预分配byte buffer、4096-byte页first-fit分配；分池和统一底层buffer两种模式均有运行验证。Block Table包含Epoch/Object/Frame/Block/arena、Generation、引用数量、pin、状态和byte范围。Selection拥有Union原ID及四层预计算Strict offsets。Epoch保持单对象单Prompt、正向连续stride1、无过滤/FramePrune、固定SMR参数。`t_safe=max(7,f+2)`，`t_retire=f+7`；Mask绑定来源Handle，错误Epoch/Generation拒绝。

Union按原ID升序；E_gray只提供Strict参考，没有复制失败的Segment路径。Strict每次读取直接使用offset，原ID及feature原序不变。动态位置函数按原ID和当前age恢复空间+时间FP32编码。PointerStore单独保留Prompt与最近15帧指针，带独立Epoch校验。

迁移先按mask计目标容量、分配目标，再构建索引、逐行copy、发布新的Frame+Selection；旧页retire后等待所有lease完成才recycle。发布前四阶段故障注入回滚目标，不覆盖旧状态。完整读取lease未完成时禁止压缩；非完整snapshot引用可延迟旧块释放。已Compact块拒绝full read，不因其恰好含4096个token而静默切回Dense。过期Selection使用Handle快照校验，避免跨发布保留裸表指针。

当前是单writer、host模拟completion票据，未实现真实Vulkan Fence或多线程发布协议。CPU池为虚拟地址连续byte buffer，不承诺物理连续。

## PC Native验证

构建：MinGW-w64 GCC16.2.0、C++17、CMake/Ninja，`-ffp-contract=off`，无fast-math。`native/build.ps1`为独立构建入口；未改HarmonyOS主工程或其他实验目标。

`validate_native.py`复用SM3-C新鲜在线baseline保存的真实Memory/位置与四层Mask，并采用SM3-B模型生成的canonical空间/时间表。两策略×四布局/保留规则×两存储格式×两arena组织，共32配置。每配置392次真实读取和80组Union/Strict数组对拍；Native二进制结果经pipe逐字节与Python/原始在线参考比较，不以校验和代替内容对拍。输出流只保留SHA和逐案例日志，避免无必要地存储重复巨量输出；fixture、源资产哈希均保留。

验证内容：原ID顺序、原始64维feature、动态位置逐位一致；16帧四层Union/Strict索引一致；按真实预测时刻执行写入/压缩/稀疏读取/退休/回收；Epoch关闭无未释放页。该资产可读取prediction1..17，实际写入Memory0..16；末帧17的新feature未在baseline ma输入资产中保存，因此没有伪造该次新写入。完整18帧在线新写入已属于SM3-C证据，本轮是Native核心重放，不是重新完成Native整模型闭环。

主单元测试含12组格式/arena/layout组合及容量满、碎片、pin、过期Epoch/Generation、重复release、full-read未完成、旧snapshot延迟回收、四阶段回滚、OOM迁移回滚、Epoch关闭/重建、pointer epoch、无效契约。`test_edges.cpp`再覆盖四组真实空/全mask压缩、错误Mask Generation和full-read拒绝。

ASan/UBSan确实尝试构建，MinGW链接器报缺少`-lasan/-lubsan`，日志见`native/sanitizer_build.log`；**未执行sanitizer**。普通单测和边界检查不等于原生内存安全已由sanitizer证明。初次构建的C++声明解析错误也保留在build.log，已修复后重建。

## 存储精度

FP32 Pool接收原Predictor缓存舍入后提升为FP32的feature；不会重新启用模型半精度算术。BF16Bits Pool以uint16编码相同值，Strict读取按高16位移回FP32；索引/位置/计算仍FP32。

实际测试200014个FP32位模式，包含随机值、RNE边界、正负零、subnormal、极值、Inf和NaN。Native与实际PyTorch CUDA的BF16编码位模式全部一致；非NaN与CPU也全部一致。737个NaN样本CPU返回0xffff、CUDA/Native返回0x7fff，明确采用原GPU模型的规范化语义。65536种BF16位模式的Native解包经全枚举逐位检查。原始输入、Native/CPU/CUDA编码结果及JSON均保存在`native/results/`。

这证明CPU实现的存储语义，不证明Mate80支持16-bit storage、BF16指令或GPU解包收益；没有启用BF16/FP16算术。BF16位模式在host有效，后续shader可考虑用uint32打包两个值，仍须真实Vulkan验证。

## 公平容量与归因

`capacity_comparison.csv`记录每预测时刻及汇总。所有对照总backing预算为24MiB；完整历史保留控制使用Dense24MiB，其余分池为Dense12+Compact12MiB，统一模式为共享24MiB（空的第二arena容量0）。同一存储格式比较，不能把BF16与FP32差异归功于Union。

Original_history是同一Native管理器下保留全部完整feature的容量控制，不是复刻原Python所有STL/张量缓存细节。A_dense仅滚动淘汰空间退休帧，不压缩；B_union/E_gray在相同退休规则上再压缩。因此Original→A是历史淘汰，A→B才是Union增量收益。E/B相同有效feature数，不用Gray布局宣称额外载荷节省。

完整控制最后保留17帧，FP32/BF16有效载荷17/8.5MiB；滚动Dense最后7帧，7/3.5MiB。B/E最后保留Prompt+最近Dense与5个历史并集，精确字节依策略见CSV。页内padding、空闲区外部碎片、metadata及迁移时旧+新共存峰值单列；预分配容量始终24MiB，不因payload减少而下降。统一buffer可借用两逻辑角色空闲空间，分池存在一边容量不足而另一边空闲的风险；本负载两者均可运行，没有据此宣称任意负载下统一模式总是更优。

Native迁移直接从旧行copy至目标，无Python版的整块feature临时数组；仍存在旧Dense与新Compact的同时占页。Stats的peak包含目标分配到发布之间的重叠；metadata为vector有效元素字节，不含STL节点、capacity余量或进程RSS。故结果不是整个进程峰值降低的证明。没有GPU内存或端侧性能数字。

最终检查：`native/results/verification.json`确认32配置、12544次真实读取、2560组Union/Strict数组对拍全部通过；CTest两项测试通过，包含12组参数化主场景及额外4组空/全mask存储场景。WSL探针发现Ubuntu存在，但未找到g++/clang++/c++/gcc，未安装系统包，sanitizer仍未执行。

公平FP32分池对照的最终feature payload：完整历史17,825,792 bytes；滚动Dense7,340,032 bytes；B/E Top-K2,703,360 bytes、MTP4,118,528 bytes。BF16Bits同精度对照各减半（页padding及uint32 metadata不同比例减半）；具体迁移峰值和碎片见CSV。

## 交付与结论

补充状态（2026-11-29，用户授权安装后）：WSL Ubuntu已安装GCC15.2/CMake/Ninja及sanitizer依赖；现有core_contract、mask_edges已在ASan+UBSan+leak detection下通过，0失败。安装前的缺库/未执行记录保留为历史；当前以`native/SANITIZER_VALIDATION_REPORT.md`及原始日志为准。该补充不扩大到真实Trace重放或Vulkan同步验证。

详见`SM4A_BACKEND_READINESS_AUDIT.md`和`SM4B_VULKAN_IMPLEMENTATION_PLAN.md`。B_union Strict维持主候选，E_gray Strict仅消融。Native数据结构具备继续隔离Vulkan探针的条件；动态SMR selector/FIFO和完整模型各模块仍需分别集成验证，不能直接启动完整视频GPU部署。

复现顺序：`native/build.ps1`；`experiments/run_python_args.ps1 native/validate_native.py`（脚本用完整项目相对路径）；`validate_storage.py`；`summarize_native.py`。CPU/CUDA编码参考需现有PC Torch；C++核心和主单测不需要Torch。原始日志、fixtures、对拍CSV、容量CSV、精度位模式和哈希都在native目录。本轮不推送远程，完成后暂停等待审核。
