# SM4-B Caps → Async → Smoke → 76 Cases 验收报告

日期：2026-11-29。本次仅隔离Vulkan Memory子系统验证；按用户要求完成76案例后停止，不开展完整Trace GPU生命周期或正式Profiling。

## 阶段结果

| 阶段 | 实际结果 | 原始目录 |
|---|---|---|
| Caps | Maleoon920初始化、资源能力查询成功，APP_CASM_EXIT=0 | device_results/app-20261129-163955-caps |
| Async | 两次提交均观察到VK_NOT_READY=1；待完成lease阻止复用，Fence完成后回收；GPU fill/copy/readback逐位成功 | device_results/app-20261129-164131-async |
| Smoke | Top-K t7/f1 A_dense与B_union，两个案例四层逐位成功 | device_results/app-20261129-164220-smoke |
| Cases | 76/76完整输出、APP_CASM_EXIT=0、GPU输出与PC参考逐字节相同 | device_results/app-20261129-164313-cases |

此处单案例的A_dense/B_union用于正确性，不是正式性能配置B0_original/B1_rolling/B2_union/B3_gray的完整生命周期重测。没有计算加速比，也未引用历史P2A/P2B/GPU时间作为本轮性能结果。

## 实测设备与资源

设备型号参数VYG-AL00，系统7.0.0.111(SP12C00E111R3P4)；GPU名称Maleoon920，vendor=6629，device=536875008，driver raw=3104880233，Vulkan raw=4206901（1.3.309），compute family=0。Kirin9020仍依据既有设备交接记录；本轮`const.hardware.chipname`/`const.soc.model`未暴露有效值，未将GPU名或型号代替新鲜的SoC参数证明。定向查询及失败输出保留在soc_parameters.log和首轮caps目录。

Storage Buffer range=1,073,741,824 bytes；storage descriptor offset alignment=256 bytes；non-coherent atom=64 bytes；timestampValidBits=64、period=156.25ns；最大workgroup invocations=512、x大小512；subgroup size=64、supportedStages=48、operations=511。Fence使用core接口；timeline feature查询为支持，但未启用或验证其执行路径。

Heap0=16,015,036,416 bytes、Heap1=671,088,640 bytes，均报告device-local heap flag。Memory type原始flags分别7/11/17/33，实际本次Buffer选择type0（device-local+host-visible+coherent）。这些属性不意味着零拷贝或物理地址连续；测试显式使用staging、vkCmdCopyBuffer、dispatch和读回。Caps仅验证timestamp能力，没有采集本轮GPU kernel时间。

## 真正执行与数值检查

Native代码为直接Vulkan：FP32 bit-copy Compaction、Strict Gather及动态位置恢复Shader；无ncnn或CPU feature计算回退路径。CPU构建Union/Strict metadata并上传是已批准的初始方案，不计作GPU索引构建成功。

76案例包括Top-K/MTP、初始化、frame7/12/17的五个中间历史帧，以及空/全mask；每例四层，304层输出。独立解析器验证原始ID无重复、严格升序、集合/offset映射恢复、feature位模式、动态空间+时间位置和完整文件长度。结果：

- 76/76文件与Native CPU/Python期望逐字节相同。
- 非空层288，空选择层16；空选择不dispatch Compaction/Gather/Position，不将其算作非空shader计算成功。
- feature元素18,779,392、position元素18,779,392、Token ID293,428；全部位差异0，无NaN/Inf。
- B_union日志均有Compaction完成Fence后发布及四层读回；target在单案例四层之间保留GPU数据，没有每层重新上传feature。

GPU Union集合和Strict索引由CPU Native核心构建、作为GPU只读metadata消费，GPU结果验证了其恢复映射；没有执行GPU prefix/稳定压缩构建算法。case header用age和manifest保存真实Trace帧，单案例Native pool局部frame编号固定为1，不等于已验证跨帧Block Table/FIFO调度。

## 异步引用证据及适用边界

Async原始日志顺序为recorded leases → submit1/submit2 → 两个Fence状态均1（VK_NOT_READY）→ reuse_blocked=1 → 两次FENCE_COMPLETE → readback bitwise PASS。源页被第二个copy提交引用，目标页也保留独立lease，空闲第三页分配时未重用待完成页。待完成页退休后只在最后lease释放时回收。

此证据覆盖受测的两提交fill/copy路径，以及案例中同步Compaction后发布/读取；不能推广为完整多帧GPU生命周期、所有OOM回滚、通用epoch销毁或任意在途深度都已验证。完整Trace GPU生命周期、故障注入、正式容量搜索仍待后续审核。

## 失败与修复保留

1. 首轮shell执行已chmod755，仍被系统拒绝（Permission denied、exit126），Vulkan未启动。日志在device_results/20261129-163011-caps及caps_session.log；没有据此宣布GPU不支持。
2. 增加独立CasmAbility、CasmMemory页面及libcasm_memory_probe.so，应用沙箱调用同一Native代码。原CMake/module/pages文件和安装前签名HAP已保存在app_backup；仅新增实验入口，未改CPU算法、vendor或其他模型模块。
3. 第一次应用启动因锁屏拒绝（10106102），用户解锁后继续。
4. 首次应用结果上传遇到chunked PUT没有Content-Length，PC server解析失败；修复HTTP framing后换新run目录重跑Caps，旧失败目录app-20261129-163413-caps和app_server.log保留。之后各阶段SUITE_COMPLETE已回收。

## 分配与容量口径

逐BUFFER原始logical size、vkAllocateMemory request、binding alignment、memory type/flags已从76例日志提取为allocation_requests.csv。它是**分配事件**，不能把所有事件字节求和称作峰值，因为staging会创建销毁。每个case有新8MiB GPU arena，同时复用的Native allocator有8MiB Host backing；另有metadata/output/位置/staging/readback。没有测得完整生命周期最小池容量、全部GPU物理内存或进程峰值，也没有DRAM/cache数据。

当前GPU常驻仅限单案例Compaction到四层消费期间；每个job结束销毁Context/Buffer，不是跨视频帧的GPU常驻系统。正式公平重测和容量搜索继续受SM4B_BASELINE_RETEST_PROTOCOL.md约束。

## 交付与停止

数字结果：主案例目录numeric_comparison.csv、layer_comparison.csv、structured_verification.json、allocation_requests.csv；所有.gpu原始输出及每例stdout/stderr均保留。复核脚本verify_device.py和validate_case_stage.py。设备代码、Shader、ABI检查和SM4-A sanitizer补充记录均保留。

结论：本次Caps/Async/Smoke/76案例门槛通过；可以供审核决定是否继续完整GPU生命周期和正式Profiling。不能称为完整SM4-B已验收、MemoryAttention集成完成或EfficientSAM2加速已得到证明。未启动SDPA改写、FlashAttention、Query Sparsity或NPU，未推送远程。
