# Phase D MVP-02-B：统一 Benchmark 接口

## 1. 范围

本接口只用于 Issue #8 的离线 PC 最小正确性实验与单次 Runner smoke。它不属于正式推理入口，不连接 A 端实现，不执行设备操作，也不定义性能验收标准。

- Task：`urn:uuid:e34b4e8c-6824-425f-9ab8-8dce57f8bff5`
- 科研基线：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`
- 复用 MVP-01-B 普通成果：`846fab162f5632016c646b2b8ecbf241394c8c8a`

## 2. 变体生命周期

`benchmark_variant.hpp` 定义框架无关的 C++17 `IVariant`：

```cpp
class IVariant {
public:
    virtual ~IVariant() = default;
    virtual std::string Name() const = 0;
    virtual void Write(FloatView source, FloatBuffer *destination) = 0;
    virtual PrepareStats Prepare(const PrepareInput &input) = 0;
    virtual ReadResult Read(OutputWorkspace *workspace) = 0;
};
```

调用顺序为 `Write → Prepare → Read`。`Read` 前未完成 `Prepare` 会抛出异常。计时器、运行环境和设备控制均留在变体外。

### Write

三个变体共用同一转换：输入 NCHW `[1,64,64,64]` FP32，输出 Token-major `[4096,64]` FP32。转换不改变数值，仅改变行列访问顺序。

### Prepare

`PrepareInput` 显式提供：

- 已转换的 Token-major Bank。
- Token-major 空间位置编码。
- `[7,64]` 时间位置编码及 `tpos`。
- 可选 SMR int64 ID 所有者。
- `filtered` 标志。

条件帧和最近帧使用 `filtered=false`、空 SMR 所有者，输出全部 4,096 个 Token。历史帧使用 `filtered=true`，SMR 必须恰含 204 个范围在 0–4095 内、严格递增且唯一的 int64 ID。任何变体都不会静默排序、去重或截断非法输入。

`block_ids` 是为后续 A 端适配预留的统一字段。**本轮 B 端拒绝非空 `block_ids`，不表示 A 已接入或已经通过集成验证。**

调用方必须保证 Bank 和位置输入存活到 `Read` 结束。变体通过 `std::shared_ptr<const std::vector<int64_t>>` 保留 SMR 所有者。

### Read

三个变体共用 `OutputWorkspace::ClearAndReserveB`、`AppendRow` 和 int64 输出 ID 契约：

- Feature：从原 Token-major Bank 拷贝所选 Token 的 64 个 FP32。
- Position：`spatial[token * 64 + c] + temporal[tpos * 64 + c]`。
- IDs：按基线升序输出原始 int64 Token ID。

`ReadResult` 同时返回输出视图和读取操作计数。视图由 Workspace 所有；需要跨阶段比较时，Runner 在计时外深拷贝为 `OutputSnapshot`。

## 3. 三个 B 变体

| ID | Prepare | Read | 索引元数据 |
|---|---|---|---:|
| B0 | 校验 SMR 并保留所有者 | 扫描 4,096 Token，每个 Token 执行 `std::find` | 0 字节 |
| B1 | 复用 MVP-01-B `SelectionTable`，构造双向索引 | 遍历 `token_by_output[0..203]` | 17,200 字节 |
| B2 | 校验 SMR，保留所有者并直接复用 `vector.data()` | 直接遍历原 SMR 的 204 项 | 0 字节 |

B1 首次构造写入 4,300 个数组项；每次 Build 的 reset＋填充写入 4,708 项。B2 不复制 ID 值、不改变 ID 类型、不排序、不创建逆表，也不分配动态索引。B2 的“零复制”仅指 SMR ID 索引；Feature 和 Position 输出语义与 B0/B1 完全相同。

## 4. Runner 测量边界

每个 Case／变体独立执行一次，使用 `std::chrono::steady_clock`，单位为 ns：

| `phase` | 实际计时范围 |
|---|---|
| `write` | 仅 Bank NCHW → Token-major |
| `prepare` | 仅当前变体 Prepare |
| `read` | 仅当前变体 Read |
| `prepare_read` | 同一代码块中连续执行 Prepare 和 Read |

`prepare_read` 是真实连续测量，**不是 `prepare` 与 `read` 独立样本的求和**。输出 Snapshot、逐位比较、CSV 写入和哈希计算均在计时外。Checksum 使用 FNV-1a-64 覆盖 Feature、Position 和 int64 ID 原始字节，并写入观测 CSV，保证结果被实际消费。

每 Case／变体只有一个 smoke iteration，不计算均值、分位数、Speedup 或性能排名。纳秒数据只用于证明 Runner 真实执行并保留原始记录。

## 5. 输出文件

- `results/runner_smoke.csv`：264 条计时记录；字段为 `suite,case,variant,pair,round,segment,iteration,phase,elapsed_ns,iterations_per_sample,output_tokens,status`。
- `results/runner_observations.csv`：66 条变体观测；记录构造／Build、校验、排序、扫描、find、直接索引、输出容量、逻辑 payload、所有权观测和 Checksum。
- `results/correctness_results.csv`：66 条真实 Case／变体检查及 15 条非法契约检查。
- `results/correctness_summary.json`：逐位正确性、容量和非法输入判定。
- `results/runner_summary.json`：Runner 行数、88 项 B1/B2 对 B0 对照及连续路径声明。
- `results/input_manifest.json`、`source_manifest.json`、`build_evidence.json`、`smoke_evidence.json`：输入、源码、可执行文件及测试关联证据。

公开 CSV／JSON 不包含 Tensor、模型、原始设备日志或本机绝对路径。
