# KVR-01.1 条件 K/V Bank 接口（沿用 KVR-01 冻结契约）

## 1. 生命周期与隔离

缓存键以 `(object_id, layer_id, condition_version)` 为主体，并同时绑定 K/V 权重、RoPE 版本、dtype、layout 和 generation。任一字段变化都必须拒绝旧缓存；不能只检查 K 权重而忽略 V 权重。

- `object_id`：对象身份。本轮每个视频只使用对象 1，不把不同对象放入同一 Bank。
- `layer_id`：四层各自独立，禁止跨层复用投影结果。
- `condition_version`：条件 Feature 与 Position 原始字节的 SHA-256。只改变 FIFO、recent、Pointer 或当前 Query 不得改变该版本。
- `k_weight` / `v_weight`：对应层 Linear weight 与 bias 的联合 SHA-256。
- `rope`：原始 Token ID 驱动的 `axial-cis-v1`；缓存 K 已是 Post-RoPE，不得二次旋转。
- `generation`：显式缓存代际；失效状态必须拒绝读取。

动态历史、recent、Object Pointer 及其位置不属于条件 Bank。Block IDs、SMR 或当前 Query 变化只改变紧凑读取，不使完整条件 Bank 失效。

## 2. 物理契约

每对象每层使用单 batch、单 head、FP32、token-major 连续 Tensor：

| 字段 | Shape | 元素 stride | 含义 |
|---|---|---|---|
| `k_post_rope` | `[1,1,4096,256]` | `[1048576,1048576,256,1]` | 完整条件 K，已含位置与 RoPE |
| `v_projected` | `[1,1,4096,256]` | `[1048576,1048576,256,1]` | 完整条件 V，仅 Projection，无 RoPE |
| `v_valid` | `[4096]` | `[1]` | R4 的逐原始 Token 有效位，bool |

字节 stride 为元素 stride 乘以 4；`v_valid` 以实际 bool 存储计。原始 Token ID 固定为 `0…4095`，Gather 不改变其空间坐标。紧凑 K/V 使用 `[1,1,N_compact,256]` 连续 FP32，N_compact 随真实历史 Mask 与 Top-128 选择变化。

采集文件中的条件 Feature／Position 为 `[4096,1,64]`。投影前转置为 `[1,4096,64]`，与在线 Cross-Attention 的输入方向一致。该转置不是 Bank 的物理布局改造。

## 3. 五种策略

| 策略 | 初始化 | 在线读取 | 四层实际分配 |
|---|---|---|---:|
| R0 | 无 Bank | 每帧完整 K；选中 V | 0 |
| R1 | 完整 K Projection＋RoPE | 读完整 K；逐帧选中 V | 16 MiB |
| R2 | 完整 V Projection | 每帧完整 K；按 ID 读 V | 16 MiB |
| R3 | 完整 K＋V Projection | 按 ID 读 K/V | 32 MiB |
| R4 | 完整 K；分配完整 V＋有效位图 | K 直接读取；V miss 才投影并置有效位 | 32 MiB＋16 KiB |

R4 的有效 V 载荷为 `sum_l(U_l)×1024` 字节，但分配容量始终是完整 16 MiB，不得只按有效 Token 报告内存。有效位图、miss 校验、索引写入和 Gather 均属于在线成本。

## 4. 数值边界

本轮 PC Replay 输入和计算均为 FP32。原生系统的 BF16 RNE Memory Bank 语义未被修改；PC 诊断不能证明原生 BF16 bit pattern 或跨后端逐位一致。容差固定为 `atol=rtol=1e-4`，同时报告 byte equality，不把容差通过解释为逐位相同。

## 5. CAT 潜在接口

CAT 可将同一 Bank 作为只读 K/V 来源，并复用原始 Token IDs、有效位、条件版本和分层生命周期。R3 提供简单稳定的完整物理 Bank；R4 额外提供按需有效位，可避免未使用 V 的初始化投影。

本轮没有实施 CAT Gather、Block-major 改造或零拷贝路径。是否可避免完整 compact tensor、是否能提升 CAT 或移动端延迟仍未验证。
