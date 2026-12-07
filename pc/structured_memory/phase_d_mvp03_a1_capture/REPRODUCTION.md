# Phase D MVP-03-A.1 复现说明

## 固定身份

- Issue：#10；Task：`urn:uuid:ce341dc8-6192-4c78-a995-b1c2a2e7c04d`。
- Definition SHA-256：`2d69a445bd7f08cf0a608de66ff5ba315921c56aab9415901b6714ccb3e48411`。
- 冻结科研基线：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`，U50-S64-P1 不变。
- Codex 补证：`ca614fdaa2c9021226a4035b523be492f36e93e3`；报告 `pc/structured_memory/phase_d_mvp03_a/F7_APPEND_FEATURE_SUPPLEMENT.md` 的 SHA-256 为 `0d12204373f44fd09d1367e2be0d359f69128813cb271f012dc25816feae1c87`。
- 本轮使用独立新 Run ID。旧 M2 只提供冻结模型、输入和诊断 golden，不是本轮输出资产来源。

## 公开内容

本目录只归档诊断源码、构建／传输脚本、资产 Manifest、哈希、数值诊断摘要和复现说明。`.assets/`、`.build/`、`results/local/` 与 `__pycache__/` 被排除；原始 Tensor、模型、数据集、签名材料、HAP、原生二进制和完整设备日志不公开。

## 私有资产准备

在本目录执行，`--source-bundle` 指向已有冻结的 `video_c2_dogagility_m2` bundle，`--run-id` 必须使用新的 `MVP03A1_...` 标识：

```bash
python prepare_assets.py --source-bundle <private-video_c2_dogagility_m2-bundle> --run-id <new-MVP03A1-run-id>
```

脚本拒绝非 M2／非 dog-agility／允许参考注入的源 bundle，只链接 F0–F7 所需输入、模型和诊断 golden，写入 `native_frames=8`、`native_online_start=7`、C2 和采集标记，不创建任何 `inject_*` 或 `frozen_*` 输入。

## 构建与真机执行

1. 在包含既有签名应用和构建依赖的研究工作区根目录，将本公开目录置于 `pc/structured_memory/phase_d_mvp03_a1_capture/`。
2. 运行 `python pc/structured_memory/phase_d_mvp03_a1_capture/app_adapter.py`。适配器备份并恢复 CMake、module 和页面配置，只增加 `Mvp03A1CaptureAbility` 与独立原生目标。
3. 使用项目既有 DevEco 签名构建链执行 `assembleHap`，安装生成的签名 HAP。构建完成后运行 `python pc/structured_memory/phase_d_mvp03_a1_capture/app_adapter.py --restore`；脚本逐文件核验恢复哈希。
4. 在本目录启动 `python device_server.py 8724`，通过 HDC 建立 `tcp:8724` reverse，启动 `Mvp03A1CaptureAbility`。设备只执行一次 F0–F7，不执行 ABBA 或正式性能实验。
5. 原始输出上传到 `results/local/<suite>/`。所有文件收齐后执行：

```bash
python validate_capture.py
```

成功终态为 `MVP03_A1_CAPTURE_VALIDATION_PASS`。脚本任一门失败即退出非零，不删除或放宽失败证据。

## 输出语义与验收

- F00–F07：BF16 舍入后的实际 Memory Bank、原始 `obj_ptr`、Object Score、实际 `BankEntry.ptr`。
- F02–F07：四层各 204 个 SMR int64 IDs，严格升序、唯一且位于 `[0,4095]`。
- F07：四层各 128 个在线 Block IDs，严格升序、唯一且位于 `[0,255]`。
- F01–F07：四层完整 `BuildVideoMemory` Feature／Memory Position。F00 为首帧 Prompt 路径，冻结算法不调用该函数，明确记为 `NOT_APPLICABLE`。
- 常量：空间 Position 的 NCHW 与 Token-major 形式、时间 Position、Object Pointer 投影权重和偏置、no-object Pointer。
- 原始 Pointer 是模型输出；有效 Pointer 是冻结逻辑在 `score<=0` 时回退到 `no_obj_ptr` 后实际写入 Bank 的值。验收对每帧执行位级一致性检查。
- F07 帧开始必须为 `bank=7`、`fifo=5`。F1–F5 历史分别消费 F2–F6 产生的 SMR，`tpos=5,4,3,2,1`，共 20 组关系。
- 所有浮点资产检查有限性；Manifest 逐项记录来源、shape、dtype、字节数和 SHA-256。

`PHASE_C2_VIDEO_PASS` 在这里只表示 8 帧原生结构契约、无参考注入和 B2 关闭。`diagnostic_failures` 原样保存在 `results/validation.json`，详细 CHECK 保存在 `results/diagnostic_checks.txt`；不能将结构 PASS 解释为跨后端逐位或全部数值诊断 PASS。

采集写盘和传输时间不属于正式性能数据，本轮不形成延迟、E2E、完整视频质量或 MVP-03-B 结论。
