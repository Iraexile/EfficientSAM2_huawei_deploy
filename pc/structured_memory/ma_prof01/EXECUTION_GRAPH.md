# 当前 U50-S64-P1 四层执行图与计时边界

```text
输入 curr / curr_pos / memory / memory_pos / history[layer]
  │
  ├─ 输入位置变换（帧级，单列）
  │
  └─ 对 layer = 0,1,2,3 真实串行
       │
       ├─ Self total
       │   Norm1 → Q/K/V Projection → Q/K RoPE
       │   → QK → Softmax → PV → Output Projection → Residual
       │
       ├─ Prepare total
       │   Norm2 → 全 4096 Q Projection/RoPE
       │   → 动态历史切片 + recent/Pointer 尾部
       │   → 完整 K Projection/RoPE
       │   → S64 Q Sampling → S64 QK → 完整 K 轴 Softmax
       │   → 条件 Token Mass Reduction → 256 Block Scores
       │   → Top-128 → Token IDs
       │   → 2048 条件 K/V + 动态 K/V Gather/Pack
       │   → V Projection
       │
       ├─ Cross formal total
       │   全 4096 Q × 紧凑 K → 全 KV Softmax → PV
       │   → Output Projection → recent raw-score slice
       │
       └─ FFN total
           Cross Residual → Norm3 → Linear1 → Activation/Dropout
           → Linear2 → Residual
  │
  └─ 最终 Norm（帧级，单列）

帧计时结束后的独立诊断：
recent raw scores → recent 轴 Softmax → 沿 4096 Query 求均值 → Top-204
```

## 语义约束

- 当前层的输出进入下一层；没有冻结下游 Query、冻结 Block IDs 或参考状态写回。
- S64 只用于选择；正式 Cross 使用全部 4096 Query。
- S64 Softmax 的分母覆盖完整 post-SMR K 轴，Block Mass 只归约条件帧区域。
- recent raw scores 是正式 Cross `scores` 的切片，本 PC Replay 不重复计算 recent QK。
- 独立 Top-204 诊断复现 recent SMR 的局部数学操作，但不执行下一帧因果反馈；其耗时不加入 R0 主路径，也不声称是完整 Memory 状态更新成本。
- `self.total`、`prepare.total`、`cross.formal_total`、`ffn.total` 是真实外区间；细粒度子项嵌套其中。各层 `layer_total` 与四项之差作为未覆盖残差保留。

## 与历史图的差异

- KVR R0 无跨帧 K/V Bank；不能拿 R1/R4 的初始化或缓存命中成本填补本图。
- B2 只改变原生 BuildVideoMemory 的 ID 传递，未包含在本 PC R0 图内。
- CAT-01/02A-R 从 post-projection Q/K/V 开始，只对应本图 Cross 的一部分；不包括 Prepare、Self、FFN 和串行反馈。
