# 03_瓶颈与Dense对照

- Profiling 显示 Self+Cross 的 QK/PV 约 429 ms，是主要成本。

- CFA02.1 修复重复 Output Projection 后，216/216 配对仍更慢。

- K01 CPU/GPU Host 代理均未赢 Dense；均不是 Mate 80 Kernel 证据。
