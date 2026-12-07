# Phase D MVP-03-B / MVP-04：B2 完整在线真机协议

## 固定对象与停止规则

- B0：冻结 U50-S64-P1，历史路径按 Token 遍历并以 `std::find` 筛选。
- B2：同一 U50-S64-P1，仅改为直接复用已经生成的升序 SMR IDs，保留全部输入校验。
- 固定 Codex 验收 `c19fafc46291ee8488424f834c1ae8489809a918`、候选补证 `ca614fdaa2c9021226a4035b523be492f36e93e3`。
- Mate 80、MindSpore Lite CPU FP32、4 线程、dog-agility F0–F17；F7–F17 为主要稳态区间。
- 只改变 Direct SMR IDs 开关与统一计时／诊断 I/O 模式。图、权重、SMR、Attention、Bank 数值和选择算法不变；禁止参考注入。
- 预检出现任一 B0/B2 新增字节差异、崩溃、结构异常或 Pointer／ID 契约错误，停止性能实验并保留证据。

## 预检

B0/B2 各执行一次独立完整 18 帧因果推理，开启实际输出写盘及历史参考诊断。逐字节比较全部实际 Memory／Position、Mask Logits、Bank、Memory Encoder、Object Score、原始／有效 Pointer、SMR IDs／Mass 和 Block IDs／Scores。检查 F0–F17 Bank/FIFO 元数据，重点覆盖 F8–F17 滑窗。历史参考诊断失败计数原样保留，不与 B0/B2 同输入等价性混用。

## 正式 ABBA

预检通过后，每轮顺序为 `B0(a1) → B2(b1) → B2(b2) → B0(a2)`，共三轮、12 次独立完整视频运行。每个字母均重新调用 native 入口、重新构建模型并清空 Bank/FIFO。所有作业共享相同只读输入缓存，但输出分别保存。正式模式 B0/B2 均关闭大规模 Tensor 写盘／传输和历史参考对拍，保留有限性、ID、FIFO、无注入等结构检查及相同轻量计时。

不删除不利样本，不因结果重测，不增加优化变体。

## 计时边界

- `build_memory_ms`：当前帧四次真实 `BuildVideoMemory` 调用之和，逐层时间同时记录；B2 的全部重复校验包含在内。
- `ma_module_ms`：当前特征 Token 化开始至 MA 输出转回 NCHW，包含四层 Memory 构建、逐帧图 Build、FeedInputs、MA ModelPredict、输出及 SMR/Block ID 提取、FIFO 更新和输出布局转换；不含 Track Decoder。
- `model_predict_ms`：Image Encoder、Mask-prompt／MA、Track Decoder、Memory Encoder 的真实 ModelPredict 时间之和；不包含输入加载、图 Build、Memory 构建和数据准备。
- `frame_wall_ms`：单帧 native wall time，包含输入加载、图 Build、准备、预测和 glue；正式模式不含大 Tensor 诊断 I/O。
- `clip_wall_ms`：从 bundle-ready 的 native 入口开始，包含共享初始化及 18 帧；另列初始化、全帧累计和 F7–F17 累计。排除 JPEG 解码、输入下载、结果上传和离线统计。

## 统计与判定

逐帧保留全部 F0–F17 样本，主要分布统计使用 F7–F17。每轮分别平均两个 B0 和两个 B2 的完整运行值，再计算配对差 `B0−B2`、相对降低和 Speedup；三轮均保留。报告 Mean、P50、P90、逐轮差、三轮均值、样本 SD 及 n=3 配对 t 95% 区间（仅作小样本不确定性描述）。

“稳定正向净收益”要求三轮配对差均为正且 95% 区间下界大于零；均值为正但区间跨零记为不可辨识，负差如实保留。完整 Memory 构建、MA 完整模块、纯 ModelPredict、帧级 E2E 和完整片段分别判定，不用单一局部收益替代在线净收益。没有稳定实际净收益则停止 B2，不开展额外优化或反复重测。
