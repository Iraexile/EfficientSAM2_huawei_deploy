# Phase D MVP-03-A：F7 历史筛选逐字节补证

## 固定身份与裁决

- 延续 [Issue #10](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/10)，Task `urn:uuid:ce341dc8-6192-4c78-a995-b1c2a2e7c04d`，Definition SHA-256 `2d69a445bd7f08cf0a608de66ff5ba315921c56aab9415901b6714ccb3e48411`。
- 被补证的独立候选固定 Commit `ece07bfb6ebf6b728e358c7d19d61d2226fbc125`。本补证只新增测试、20 组 CSV 和报告，不改候选/生产 helper、不启用候选开关，也不覆盖前一版 `REPORT.md`。
- **历史过滤局部正确性 PASS：20/20。完整 `BuildVideoMemory` 真实 M2 F7 验收仍 BLOCKED。**局部结果不证明净性能、模型质量或完整拼接的数值正确性。
- GACP Bootstrap 为 `verified`，仓库 ID `1470223827`，协议源 Commit `7cb657f255f51423e608fca3f0fa49d08f4b9202`；原候选 ordinary artifact 完整性与任务关联均 `verified`。Issue #10 投影仍 `unverified`，CLI 报 `INTEGRITY_ERROR: Fixed definition archive is not retained by its task branch`。本轮依用户直接授权执行，不创建正式 Approval、Claim、Result 或改变任务状态。

## 同源 Object Pointer 查找

原 M2 bundle 的 `manifest.json`（SHA-256 `a2dd8a7a68903e0b97ad7104f9dc356f307ce7bf7703691d16bfe2bc1bafe7b0`）标识 `video_c2_dogagility_m2`、`run_id=M2`、`reference_run_for_diagnostics_only=R2`、`reference_injection=false`。`prepare_phase_c2.py` 对 M2 使用 R2 参考输入，只在 F00 装入 `obj_ptr.npy`；`run_phase_c2_device.py::required_names` 不要求保存任一帧的 Pointer，`phase_c_video.cpp` 运行时取得 F00 prompt/F01–F06 track 的 `objPtr`，但诊断写盘只覆盖 object score 等量，未写 `objPtr`。

在本地项目根目录按 M2 目录与 `diag_F01`–`diag_F06_obj_ptr` 文件名递归核查，仅找到 M2 bundle 的 `inputs/F00/obj_ptr.bin`，没有同源 M2 因果 F00–F06 Pointer 原始字节。F00 bundle Pointer 来自 R2 参考输入，原 M2 `video_report.txt` 对它的数值检查记载 `max_abs=0`，但这不是 M2 因果 Pointer 的原始字节归档，不能替代同源逐位证据。M2 原报告 SHA-256 `4318d6926e674831a2adeecbeda286523712a168362c810939a970dba0a78716`；其中 `FRAME F07 bank=7 fifo=5`，历史 `PHASE_C2_VIDEO_PASS` 同时记有 `diagnostic_failures=199`，不能据此声称完整数值严格通过。未混用 R0/R2 Pointer、未重新运行模型。

## 直接调用共用 AppendFeature 的真实 F7 局部对拍

前次 `asset_audit.json` 对 F00–F06 的 7 份 Bank、F02–F06 四层 20 份 int64 SMR ID、两份 Position 常量共 29 份 M2 资产校验大小和 SHA-256，结果 29/29 匹配。新测试 `test_f7_append_feature.cpp` 实际使用其中 5 份历史 Bank、20 份 ID、两份 Position 常量（27 份），只从现有原始字节读取，不重生 Tensor。Bank `[64,4096]` FP32 按冻结 `Tok64` 公式变为 Token-major `[4096,64]`；空间 Position 同样转换，时间常量为 `[7,64]`。历史 F1–F5 分别消费下一帧 F2–F6 的对应层 ID，`tpos=5,4,3,2,1`。

每层每历史帧分别调用**生产入口共用**的 `sam2::mvp03a::AppendFeature` 两次：`directSmrIds=false` 使用冻结 `std::find` 顺序，`true` 逐个直接索引原 int64 ID。测试在调用前验证每组 204 个 ID 严格升序、唯一、位于 `[0,4095]`。输出 Feature 和 Position 均应为 `[204,64]` FP32，各 52,224 原始字节；顺序 trace 为 204 个 int64、1,632 字节。测试逐**字节**检查 B0/B2 Feature、Position、ID trace，并将 B2 trace 逐字节对照原输入 ID；同时检查输出长度与有限性。CSV 的首差字段在零差异时等于该列总字节数，表示无首差。

`f7_append_feature.csv` 原始字节 SHA-256 `b41989dd19631502c0ee7611e5ecbbd211c2f00264f3df7f92e53d21d112f480`。独立回读 CSV：20 行、20 个唯一 `(history,producer,layer,tpos)`，全部 PASS，Feature/Position/ID/source-ID 差异字节数均 0，有限性均为 1；合计各比较 **1,044,480 Feature 字节、1,044,480 Position 字节、32,640 ID 字节**。这是历史过滤微路径的正确性事实，未包含条件帧、最近帧、pointer Memory、完整 shape 或模型 Attention。

## 预检成本源码审计（未测量）

`ValidateDirectInput` 当前每次 `BuildVideoMemory` 调用检查整个 Bank 的元数据和所有 **5×4×204=4,080** 个 ID；生产入口逐层调用 4 次，因此同一帧会检查 **16,320** 个 ID 项，并重复遍历 20 个 ID vector 共 4 轮。预检遍历所有历史 Bank 元素而非仅当前窗口；随后共用路径又遍历整个 Bank 检查帧序。按 F7 的 7 个 Bank 条目，两处合计约 `2×4×7=56` 次 Bank 条目元数据检查；若 F17 有 17 个条目，则约 136 次。此处不扫描 Bank Feature 的全部字节，主要是元数据与 ID 校验开销。它会进入候选完整路径，因此 B2 微路径的历史收益不能直接外推为完整入口净收益。以上均为源码计数与复杂度推导，**没有计时、CPU 微架构归因或新优化变体**。

## 复现边界与停点

- 本地 PC：MinGW-W64 g++ 16.2.0，`g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -pedantic pc/structured_memory/phase_d_mvp03_a/test_f7_append_feature.cpp -o <local-exe>`，然后以原 M2 raw 目录和同一 M2 bundle 的 `models` 目录运行，退出 0；编译产物不发布。
- `AppendFeature` 对拍由真实 29 份资产中相关 27 份支持，**无需 Pointer**。完整四层 `BuildVideoMemory` 仍缺 F00–F06 同源因果 Pointer 原始字节与可核对来源，保持 **BLOCKED**；不拿局部 PASS 填补。
- 本轮没有设备、新模型、性能测量、R0/R2 指针混用、代码优化、分支合并或 MVP-03-B。归档和 GACP ordinary-artifact/v1 回读后暂停，等待科研审核。
