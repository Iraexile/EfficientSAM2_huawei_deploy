# RCR-04 · Mate 80 Q75 原生验证

Issue #30。本轮 **阶段 A BLOCKED，B/C NOT_RUN**。原生 dog F0–F17 基线只完成 F0–F12，随后应用进程退出；退出原因 UNKNOWN。必要资源修复已编译，打包签名因应用证书过期失败。尚未获得原生 Q100 和 Q75 对拍、实际缩形、完整 MA、E2E 或分割质量结论。

## 已恢复的路径与资产

固定研究依据为 P1 f90cda717d4eafdda9bf111e836a4f9cdbd51a59、原生 B2 857f330d357904c57cf3583038458d156295e51d、RCR-02 7ec040c59785d986908e8a875473b65256e7f497 和 RCR-03 b84e45fac247d0ebbd5c271454320e222c4a3612。RCR-03 的六视频质量 PASS 和 CPU 稳定性 FAIL 保留。[历史报告](../rcr03/RCR03_REPORT.md)

连接设备型号 VYG-AL00。复用已安装 Kvr02Ability、MindSpore Lite CPU FP32 四线程的原生 R0 路径。此 R0 表示完整重算条件 K/V 的 P1 路径，Host 真实 Memory 由 B2 BuildKvrMemory 构造；没有启动 KVR R1/R4 缓存变体。现行 Host 对 tail_pos_ids 使用 AsBytesI32，与 Lite 的 int32 输入一致。历史 int64 预检失败仍保留在原 KVR 成果中。

数据使用 KVR-02 已有 dog 对象 1 bundle 的前 18 帧，视频完整长度为 60。该 dog 资产源自 DAVIS 六视频池，与历史名为 dog-agility 的 M2 包存在身份区别。本轮采用 dog 的显式输入清单。已核验所用文件 SHA-256，不把历史 dog-agility 的时间或对拍转用于本次 dog。首帧提示沿用既有 bundle，后续推理无 GT 选择。输入、共享模型、各形状图的身份均已记录。[资产身份](evidence/identity.json)

新设备缓存与已有缓存隔离，模型和输入由现有应用 HTTP/HDC 运行链加载。一次独立 dog18 R0 基线从 F0 开始，真实完成至 F12，F7 已越过历史位置 ID 故障点。正式样本未产生。进程退出后只读回收日志与 13 条帧记录，保留原值。缺失结束标记，不能视为可靠完整基线。[原生部分日志](evidence/baseline-video_report.txt) · [部分帧记录](evidence/baseline-samples.csv)

## 最小图适配与 PC 验证

复用固定 KvrOnlineGraph 的 R0 串行图，仅覆写 Self 更新。Q100 为恒等 Gather/恢复，Q75 复用 RCR-01 q_map 的固定 2×2 左上、右上、左下代表和右下→右上映射。输入投影及完整 RoPE 先于 Query 选取，代表行做一次 Output Projection 后恢复原 4096 位置并加原 residual。K/V 保持全量，后续层消费本臂状态。实现沿用已有 MatMul、Softmax、Gather 和 Linear。[适配实现](q75_self.py) · [图导出](export_q75.py)

只导出 F7 一种真实形状，用现有真实捕获输入进行 PyTorch→ONNX Runtime 校验。Q100 相对未改动 R0 的最终输出最大差 0，全部输出通过浮点 1e-4 与整数严格门。Q75 对自己的 PyTorch 输出通过 ORT 验证，原始全量输出与 Q75 的差异按近似诊断保留。两份 F7 ONNX 均由既有 MindSpore Lite 2.11 转换器成功转换。未把 PC ORT 的校验宣称为设备验证。尚未完成与 RCR-02 同状态参考的独立实现对拍，也未完成转换后设备实际执行形状、fallback 与有限性验证。[Q100 原记录](evidence/q100-export.json) · [Q75 原记录](evidence/q75-export.json) · [转换身份](evidence/q75-conversion.json)

## 基线恢复尝试与实际阻塞

既有 native 路径把逐形状图存放在 kvrGraphs 中并保留到整段结束，驻留模型数随运行增长。退出日志没有给出可核验的杀进程原因，资源压力仅为待验证假设。本轮最小修复在各帧图输出已拷贝完后释放图缓存，保持算法和输出契约，所有 Build 成本仍由完整 MA/E2E 边界承担。该改动只用于独立研究副本，两臂若继续必须采用同一底座。修复编译通过，设备行为未验证。[native 副本](native/kvr02_video.cpp)

首轮打包因 Java 不在构建 PATH 失败，补齐同一进程路径后进入 SignHap。实际签名器报告应用证书已于 **2026-12-11 19:45:18 JST** 过期，报 11013002。新测试 HAP 未安装。当前停止点需要恢复合法有效的应用签名配置，再构建同一隔离版本并完成可靠基线。临时应用源码按备份 SHA-256 恢复，其他既有工作区修改保留。[签名阻塞](evidence/build-blocker.json) · [恢复核验](evidence/source-restoration.json)

独立命令行探针曾检查现有设备执行入口，设备拒绝在 /data/local/tmp 中执行该文件；随后使用既有已安装应用。传输与转换准备的两处命令路径错误均已修正。它们没有产生正式性能样本。保留所有原始私有日志，公开记录实际结果与必要错误。[阶段状态](evidence/stage-status.json)

## 阶段门与交付边界

| 项目 | 结果 |
|---|---|
| PC Q100 相对原图、Q75 相对本实现 ORT | PASS |
| F7 Q100/Q75 Lite 转换 | PASS |
| 设备未干预基线完整 F0–F17 | BLOCKED，实际完成 F0–F12 |
| 设备 Q100 集成对拍与 Q75 执行缩形 | NOT_RUN |
| B · 三轮 ABBA/BAAB/ABBA、MA/E2E 与片段质量 | NOT_RUN |
| C · 六视频原生全长质量 | NOT_RUN |

本轮提交提供候选代码和停止点证据，阶段 A 仍需完成后才可进入 B。B 的 MA、E2E、J&F 和稳定性门、技术无效条件应在正式计时前按 Issue #30 冻结。固定基线未合并或替换。模型、图权重、原视频、签名材料和大 Tensor 保存在本地。[原始字节清单](evidence/MANIFEST.json)
