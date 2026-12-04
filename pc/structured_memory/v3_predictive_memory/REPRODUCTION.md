# V3-MVP03 复现说明

## 环境

- Windows 11，Python 3.12.16。
- 项目环境：`pc/.venv/Scripts/python.exe`。
- PyTorch 2.11.0+cu128，CUDA 12.8。
- NVIDIA GeForce RTX 5070 Ti Laptop GPU。
- 基准 Commit：`649f547f2fdefc78c7ea4fa730f8de99a0a8da96`。

具体版本与单点硬件信息见 `results/summary/phase0_environment.json`。正式 Phase A 计时需另记录温度、频率和功耗采样；Phase 0 的环境记录不是 Profiling 结果。

## Phase 0

从仓库根目录执行：

```bash
pc/.venv/Scripts/python.exe -m unittest discover \
  -s pc/structured_memory/v3_predictive_memory/tests \
  -t pc/structured_memory/v3_predictive_memory -v
```

```bash
cd pc/structured_memory/v3_predictive_memory
C:/Users/hp/EfficientSAM2/pc/.venv/Scripts/python.exe -m src.phase0_inventory
```

第二个命令会重新读取并哈希约 5.56 GB 的历史文件，但不会执行模型或修改历史结果。逐文件结果写入 `results/summary/phase0_asset_inventory.jsonl`。

## 后续阶段的强制顺序

1. 补采 D3 在线 O1 自身状态并核对历史 Events/输出。
2. 验证历史固定 ID 重放的数值等价性。
3. 等价性通过后才执行 A0/A1 正式 ABBA 计时；A2 probe-inclusive 单列。
4. 依次执行 B、C、D，各阶段独立验证和提交。

当前 Phase A–D 尚未执行，本文件不包含未运行的命令或结果。
