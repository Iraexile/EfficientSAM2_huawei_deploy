# Mate 80 固定输入 Replay 可行性

## 结论

现有 PC 与原生资产足以支持 KVR-01 的接口设计和 PC 小规模 Replay，但尚缺原生跨帧 Post-Projection K/V Bank。后续需要新增一次诊断采集，或从同源投影前资产生成并单独验证，不得把缺失资产写成已存在。

## 已有输入契约

当前 A3 导出 Replay 接收：

- `curr`、`curr_pos`。
- 四层 `memory0..3`、`memory_pos0..3`。
- 四层 `block_ids0..3`。
- Feature 为 FP32，Block IDs 为 int64。

该图消费已选择 IDs；完整在线 Selector 位于其上游。不能因 compact graph 只接收 2048 个条件 Token，就推断 Selector 只需要选中 K。

真实 PC Trace 已包含：

- 四层 Memory／Position、History Mask 和动态 Block IDs。
- 投影前 K/V、Projection 输出、Post-RoPE Q/K、Projected V。
- Attention 概率、Recent scores／V、各层及最终输出。

因此可以增加“完整条件 Post-RoPE K／Projected V”作为 Replay 输入，并对无缓存参考做逐层对拍。

## 原生资产缺口

Run `MVP03A1_20261207T0900Z` 提供同一次 Mate 80 F0–F7 因果运行中的：

- F0 Bank、空间位置、`tpos` 常量。
- F1–F7 各层 BuildVideoMemory 和 Memory Position。
- SMR／FIFO、Pointer 与相关诊断。

KVR-00 已验证其前 4096 条件 Token 的跨帧、跨层输入一致性。它没有保存四层完整 Post-RoPE K 和 Projected V Bank，所以还不能直接执行原生跨帧缓存等价 Replay。

后续采集必须只增加诊断输出，保持模型计算、BF16 Bank、SMR、选择、FIFO 和推理语义不变，并使用新 Run ID。诊断写盘时间不得进入性能计时。

## 建议 KVR-01 Replay 输入

```text
fixed:
  model identity, four-layer K/V weight-bias identities
  condition Feature / Position source hashes
  condition_K_post_rope[4][4096][256] FP32
  condition_V_projected[4][4096][256] FP32
  RoPE table and original-token-ID contract
per replay frame:
  curr, curr_pos
  non-condition memory / position / pointer tail
  current causal SMR and recent state
  four-layer Block IDs only for fixed-input operator replay
reference:
  no-cross-frame-cache outputs from the same input
```

对于固定输入算子 Replay，可以冻结真实 Block IDs，以隔离 Gather、Attention 和缓存等价性。对于在线因果验证，必须恢复实时 Selector，不得冻结 IDs、Memory、Mask 或下游 Query。

缓存 K 必须直接作为 Post-RoPE K 消费。若接口重新接收原始 RoPE IDs 并再次旋转，则接口错误。V 不接收 RoPE。

## 与 CAT-00 的协调

KVR-00 与 CAT-00 并行，本轮不冻结共同 Case 集，也不修改 CAT 输入契约。后续应共同确认：

1. 3–6 个校准 Case 及同源 F0／在线帧输入。
2. PC、ORT 与 MindSpore Lite 的 Tensor 布局、dtype、shape、坐标和 ID 编码。
3. FP32、4 线程、编译优化等级、模型构建及运行时版本。
4. 初始化、缓存构建、读取、Gather、Attention 和 E2E 的独立计时边界。
5. 相同输入资产、相同观测点和原始样本保存格式。

既有 native 构建曾使用 `-O0`。后续若改用其他优化等级，必须作为新构建重新做对拍和独立性能实验，不能与旧结果直接混合。

## 可行但未授权的步骤

1. 先执行 PC 固定输入数值 Replay，再执行一次原生诊断采集和同源对拍。
2. 数值门通过后才执行 Mate 80 固定输入性能 Replay。
3. 最后执行真实四层在线因果闭环及完整帧级性能实验。

本轮只完成可行性判断，没有执行上述后续步骤。
