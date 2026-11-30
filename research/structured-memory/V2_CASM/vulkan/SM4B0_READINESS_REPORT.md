# SM4-B0 设备连接前准备报告

状态：离线准备完成，等待用户确认Mate80连接及调试授权。没有调用hdc枚举、推送或执行手机程序；没有任何本轮GPU正确性/性能结论。

## 已完成及验证

- 独立CMake项目，HarmonyOS ARM64 `casm_memory_probe`、ABI测试和CPU reference构建成功；未修改主HAP或其他模型模块。libvulkan.so/libc.so由设备提供，libc++_shared.so打包在独立device目录。shell执行权限、设备Vulkan访问权限尚待真机；若受限制，需独立实验HAP wrapper，不能把ELF构建成功当成可执行成功。
- 原SM4-A `casm::Pool`直接复用，承担页分配、Handle/Generation、pin、retain/release和延迟回收。Vulkan GPU arena持有实际GPU数据。Host allocator仍有8MiB backing，另有fixture/reference临时CPU数据，均不是零开销，不能遗漏或称作零拷贝。
- FP32 Compaction、Strict Gather、动态位置恢复shader编译为Vulkan1.1 SPIR-V，spirv-val通过；静态反射检查binding、ArrayStride=4、Push32字节/offset0..28通过。Compaction/Gather实际消费显式BlockDesc64字节+SelectionDesc32字节header，校验Epoch/Generation/stride/source范围，未上传STL对象。
- Host/ARM64 static_assert检查POD字段offset；PC ABI/页lease测试通过；新ABI测试使用已有ASan+UBSan+leak detection通过，无新依赖安装。Vulkan资源构造部分失败清理、命令取消和Fence完成释放代码已编译，真实行为仍待设备。
- 76个案例由SM3-C新鲜在线baseline生成：Top-K/MTP、初始化、7/12/17帧、每个中间历史帧四层选择、空/全mask。独立Native CPU输出与Python期望文件76/76逐位一致。GPU输出为0，全部WAITING_DEVICE。

## ABI、边界与精度

feature为FP32 token-major，每行64×4=256字节；GPU descriptor的byte offset为显式lo/hi words，当前shader只接受hi=0，Pool8MiB满足32位地址。索引/Strict offset单位是token；push中的base/index为32-bit word offset。输出每层依次为feature[count,64]位模式、原ID[count]、position[count,64]位模式。位置按原ID恢复并与当前age时间向量相加，不用保存的完整memory_pos替代候选逻辑。

绑定始终以offset0覆盖独立Buffer，满足descriptor offset alignment；子页在shader内部用word offset寻址。设备实际allocation binding alignment、storage range、memory types/heap及非coherent flush/invalidate仍在--caps/Buffer日志中实测，未用PC对齐假设代替设备参数。Shader越界/陈旧header会跳过写入，输出先poison，最终必须与PC期望逐字节比较，不能以进程exit0视为正确。

## 连接后的分阶段验证

1. `run_device.ps1 -Stage caps`：保存型号/系统/芯片字段和Vulkan device/queue/limits/heap/extension信息。芯片字段若为空或无法确认，应继续核实，不能仅靠型号认定9020。
2. `-Stage async`：真实GPU fill→copy→readback，两个不先wait的提交，分别retain源/目标页；回收只在Fence完成后释放lease。日志区分recorded/submitted/completed。Fence可能在host观察时已完成；需要后续压力测试证明更广的在途场景，不把单次快完成当作全部异步安全证明。
3. `-Stage smoke`：同一个真实Top-K frame7的A_dense原Token Gather和B_union Strict，PC bitwise验证后才扩大至`-Stage cases`。脚本会保留每次独立结果，不覆盖旧实验。
4. 全Trace GPU lifecycle、OOM/迁移故障注入、通用Epoch关闭、真正多帧在途回收仍需继续实现/验证。当前--case是单帧Memory正确性框架，不称为完整Trace GPU调度或在线模型。

独立性能框架遵循`SM4B_BASELINE_RETEST_PROTOCOL.md`及`benchmark_protocol.json`：B0_original/B1_rolling/B2_union优先、B3_gray次之；既有case runner不是最终performance runner。CPU index路径正确后才增GPU prefix/稳定压缩；Timestamp实际采样、完整生命周期公平基线、最小容量搜索和BF16Bits GPU实验尚未执行。历史P2A/P2B/GPU性能不参与新加速比。

## 当前八个问题的状态

GPU常驻、真实同步安全、GPU逐位恢复、Union收益、摊销、实际最小Buffer和BF16Bits GPU正确性全部**等待真机或后续实现**。本轮只具备开始隔离资源/FP32正确性探针的条件，未具备进入SM4-C的验收证据。

## 操作说明

离线重建：`build_offline.ps1`（使用已有WSL glslang/spirv-val及DevEco SDK），`prepare_cases.py`，`verify_offline.py`，`package_device.ps1`。SPIR-V与ABI结果见spirv_abi.json，CPU结果见offline_reference.csv。全部新增代码/产物在本目录，原Native核心、vendor、模型和历史结果未改，未推送远程。

请连接Mate80、开启USB调试、解锁并授权当前电脑，回复确认后才执行上述caps阶段。当前不要直接运行全部cases或性能采样。
