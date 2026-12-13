# RCR-04 复现与证据回算

本目录保存独立候选及公开小型证据。权重、DAVIS图片、捕获大张量、HAP/SO和签名材料不公开。已完成运行无需重做；`analyze.py`、`analyze_full.py` 仅读取既有结果，不运行模型。

## 环境与来源

P1工程及模型固定身份见报告；原生共用 `entry/src/main/cpp/mslite_runner.cpp` 与 B2 blob 一致。`dependencies/` 保存本次实际使用的两份本地 KVR 源码原字节，来源当时未跟踪，不能声称位于 B2 commit。复现时在私有 KVR 根的 `src/` 恢复这两份文件，使其相对定位的 `artifacts/captures/dog/reference/F07..F16` 与原资产相符；不要直接在 `dependencies/` 执行它们的多变体主程序。本轮只调用 R0 构造和输入/ORT校验函数。

Python 3.12、现有PC环境的PyTorch/NumPy/ONNX/ORT与固定DAVIS evaluator，MindSpore Lite 2.11 converter_lite。DevEco JBR bin 应加入同一构建进程PATH，DEVECO_SDK_HOME指向既有SDK。实际运行库、图、输入原字节SHA见 evidence。主机实际使用已有可用Python解释器加原PC site-packages的PYTHONPATH，未重装依赖。

## 图与原生控制（历史执行方法，不要求重跑）

```powershell
python export_q75.py --workspace <P1-workspace> --kvr <private-KVR-root> --out <private>/export/q100/S07 --mode q100
python export_q75.py --workspace <P1-workspace> --kvr <private-KVR-root> --out <private>/export/q75/S07 --mode q75
# Q75同法 --frame 8..16；F7诊断图加 --diagnostic。
converter_lite --fmk=ONNX --modelFile=<export>/model.onnx --outputFile=<export>/model
```

保留所有 `export.json` 的 checks 与 ort，不把Q75相对全量的差异当作实现失败或删掉。`prepare_shape_probe.py` 只暴露四层既有紧凑更新及最终输出，用已有Mvp05CpuAbility实际返回张量做形状/数值控制；自动伴随的单次计时不用于正式性能。

应用适配器：设置RCR04_APP_WORKSPACE，在可合法签名的既有主工程执行 `src/app_adapter.py`；只增加独立目标和Ability，构建 `assembleHap --mode module -p product=default --no-daemon`。无论构建成功失败都立即在finally执行 `--restore`，并按私有备份的SHA确认五处恢复。不要归档 `artifacts/app_adapter_backup_resigned`，其中含用户本地配置。用户已有其他修改保持不变。

B运行的 `native/kvr02_video.cpp` 没有当前C版中以 `Phase C observation only` 标识的计时外状态记录段。C版仅新增该记录，不改变算法、图或测量边界。两种实际部署HAP/SO身份分别固定在 `evidence/build-identities.json`；不能用未剥离中间SO哈希冒充部署SO。观察代码不影响B历史证据，完整基线/控制与B原始日志已保存。

## 输入与执行

`prepare_baseline.py` 核验既有dog18输入SHA并建立初始作业。设置 RCR04_PRIVATE 到私有根，`serve.py` 绑定127.0.0.1:8720，通过HDC正常反向转发8720。服务根仅允许任务queue和results/raw，权重不对外上传。

`run_one.py --private <private> --kvr <private-KVR-root> --job <unique-name> --mode A|Q100|Q75 --frames N` 使用现有独立Ability。`--diagnostics`仅用于短控制；B使用18帧、诊断关闭、固定12次顺序，见PROTOCOL。完整质量使用 `--video <name> --full-video --frames <manifest.frame_count>`，各视频独立cache_tag，A/B图尺寸不同，切换时正常覆盖。完整运行只一次/臂/视频；已有原始或部分结果目录会拒绝重用，禁止通过改名掩盖失败追加重复。

C顺序：dog60、drift-straight50、soapbox99、bike-packing69、kite-surf50、goat90，各A后B，完整有效样本共836原生帧；另保留soapbox首次未完成的37帧，不能计为第二个完整重复。采用相同图字节和底座，C观测构建只在计时外输出当前Bank/有效Pointer的FNV64及literal FIFO IDs。C性能只描述，不是新重复性能实验。

## 既有证据回算

```powershell
python analyze.py --private <private> --out <out> --dataset <DAVIS-root> --evaluator <pinned-davis2017-evaluation>
python analyze_full.py --private <private> --kvr <private-KVR-root> --out <out> --dataset <DAVIS-root> --evaluator <pinned-davis2017-evaluation> --run-map evidence/full-run-map.json
```

B统计单位是每轮两次A与两次B的稳态11帧累计均值之差，共3个配对。主分割范围排除首尾；另列F7至末帧。J/F使用固定DAVIS函数，1024² float32 logits双线性align_corners=False恢复到GT原尺寸后阈值0；GT只在推理后读取。C增量回算每视频一次，不反复推理；`--watch`只是等待尚未回传的文件。输出CSV保留每帧J、F、像素数、质量差、反馈差及时序，JSON列门/均值与局限。

public evidence/raw保留原始小型samples.csv、video_report.txt、probe.txt；输入与预测大张量只保存本地并通过SHA索引。证据清单不包含自身以避免自指哈希。最终普通成果将报告及清单SHA与固定Git commit绑定，远程原字节回读，不创建正式GACP状态。

缓存恢复只在临时页面应用 src/cache_recovery.diff，跳过native调用并上传已有缓存；空的未完成probe文件跳过。恢复后重新安装原冻结C HAP并还原页面，再恢复未完成片段。actual run-map把soapbox A映射到唯一技术恢复作业，原部分运行不删除、不冒充完整结果。

src/phase_c_observation.diff给出换行规范化后的B→C观测源码差分；反向应用可恢复B的逻辑源码，仅计时外观测段不同。部署身份以实际冻结HAP/SO原字节SHA为准，不声称重建二进制必然逐位复现。
