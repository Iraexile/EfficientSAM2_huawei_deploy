# RCR-08 证据读取与复现边界

本目录是 Issue #34 的独立候选，不能替换冻结基线。先读 `PROTOCOL.md`、`evidence/task-source.json`、`evidence/FROZEN_PLAN.json` 和最终报告。已完成原生运行不可再次执行；下列命令用于理解实际步骤，新增设备运行仍需任务授权。

## 公开与本地输入

公开的是源码、标量原始文本/CSV、图/输入/构建身份、控制对拍、统计和相对媒体索引。权重、ONNX/MS、输入二进制、完整预测、签名/HAP/SO、原视频和衍生媒体都只在本地私有目录。权重及图哈希不能替代文件本身。当前协议无权自动获取缺失私有资产。

使用原 scientific Python 环境及其已有 torch/onnx/onnxruntime/Pillow/DAVIS evaluator；不要为复现随意升级。参数 `PRIVATE` 指本轮私有目录，`HISTORICAL` 为 RCR-04 私有结果，`KVR` 为已核验原 KVR 工程，`DATASET` 为本地 DAVIS 根，`EVALUATOR` 为固定 DAVIS evaluator 包父目录。`--workspace` 是拥有原 vendor/checkpoint 和 p0_smr_trace.py 的原科研工作区。依赖原字节身份见 source-adaptation 和历史 RCR-04 PROVENANCE，原 KVR 源码当时未纳入 B2 commit，不能声称来自该 commit。

## 实际模型/入口步骤

S/Q 使用冻结 MS 原字节，不重新导出。新增 R/E 各 S07–S16 一次；真实输入、独立冻结语义参考和 ORT 检查在 `export_graph.py`，转换器设置和实际图身份见 `evidence/exports/` 与 `graph-identities.json`。`prepare_probe.py` 只给既有 R S07 添加中间输出，保留完整下游输出，不重新导出 PyTorch 模型。native 入口及五路径可恢复的临时适配见 `native/`、`app_adapter.py`；正式运行关闭诊断，所有臂同 HAP/SO。

`run_job.py` 是实际串行作业入口：显式传入 private/kvr/historical/job/arm/video/frames；存在 launch 记录或 raw 目录就拒绝。`serve.py` 只服务 active-job.json 所指定作业，不自动遍历历史队列；使用 loopback 及 HDC 映射，不开放外网服务。控制用独立 cache_tag；正式/全长同视频共享只读输入，四臂静态图使用不同不可混淆路径。

正式四轮的实际私有 driver 顺序及所有启动记录已保存。`execute_plan.py --stage formal` 是参数化的同顺序复现入口，拒绝任何已启动组；`--stage full` 另需既存 GATE_DECISION=PASS 和历史前缀匹配，不自行做科研决策。它不自动重试部分/失败运行。若晋级门未通过，不应执行 full。

## 纯离线分析

以下为参数示例（占位符须替换为已核验本地路径），不会调用设备/模型：

```text
python analyze_formal.py --private PRIVATE --historical HISTORICAL --dataset DATASET --evaluator EVALUATOR --out evidence
python audit_observations.py --private PRIVATE --root .
python analyze_quality.py --private PRIVATE --historical HISTORICAL --dataset DATASET --evaluator EVALUATOR --out evidence
python archive_raw.py --private PRIVATE --root .
```

formal 分析必须完整16次；quality 分析只有门通过且实际完成指定全长时有效，不能用 PC 结果或局部片段补齐。预测评价会复用已派生 cache，缓存命中核对 logits SHA，不重复评分。历史 S/Q 用 `cache_history.py` 从实际旧 raw 恢复布尔 Mask，并直接复用固定旧 CSV 的 J/F；逐一核验旧 raw SHA、像素数和数据集身份，不重跑推理。

本轮C曾发生主机/设备执行中断：原bike-packing只保存F0–F26，probe为空且没有完整PASS。通过HDC官方 `file recv -b` 正常debug-app文件接口回收，未改设备权限。原27帧和原日志保留并排除主统计；无序列化Bank/Pointer/FIFO checkpoint，只对这一未完成段从F0完整恢复，别名 `quality_bike-packing_R_resume1` 见 technical-interruptions/full-execution-map。`resume_full.py` 是只跳过已验证完整三个视频、继续剩余固定作业的一次性恢复器，存在已启动目标便拒绝；不是自动无限重试。原始27与新完整69的前27直接逐字节比较另列，不拼接两次运行。没有新增回收应用、重编译或更换模型HAP。

发布前 `audit_assets.py --private PRIVATE --root .` 检查所有正式/全长派发（含不完整尝试）的真实字节与记录SHA、固定分臂MS、共同模型/位置及重叠视频输入；硬链接只哈希一次。它不调用模型，不替代受保护系统运行库身份认证。

## 本地可视化

```text
python render_media.py --plan PRIVATE/media-plan.json --dataset DATASET --ffmpeg PRIVATE/tools/ffmpeg.exe --font LOCAL_FONT --out PRIVATE/visualization --public-index evidence/visualization-index.json
```

plan 逐视频列出实际 native cache、帧数、来源和缺失标签。逐帧读取同一 RGB/GT 原编号；cache SHA、Shape、像素数核对后再叠加；原始尺寸评价和展示缩放严格分开。原始 logits 双线性 align_corners=False 回 GT 尺寸后 >0，GT==1，与评分契约一致；仅显示同色同透明度和一像素轮廓，不修改 Mask。H.264/yuv420p 固定10fps离线播放，视频全解码复核帧数、编码、分辨率和帧率。PNG 固定 F7、S 活跃帧 J&F 最接近中位数（最早破平局）、各方法最低活跃帧及明确方法对的最差差值，保留困难末帧，不手选成功例。

媒体绝不进入公开 Git。相对文件名/原字节 SHA 和覆盖在公开 visualization-index；绝对路径仅本地 index-private.json 和用户回执。渲染不新增推理或设备计时。缺失臂为 DEFERRED/NOT_RUN/BLOCKED，历史参考明确标示，不能替代缺失预测。

## 完整性与权限

最终 MANIFEST 列出本目录公开文件的原始字节 SHA-256/大小，排除自身避免自引用。远程固定 commit 逐文件回读核对 SHA-256 和 Git blob SHA1；ordinary-artifact/v1 回执人工关联 Issue #34，不冒用正式 UUID、Result、Approval 或 Claim。固定 GACP source_integrity verified 不等于信任锚已解决；人工 Issue 尚不属于 CLI 正式任务投影，独立远程核验须单列。
