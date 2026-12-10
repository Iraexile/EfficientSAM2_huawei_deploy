# CFA-02 失败、修复与未解决项

1. **固定输入缺失（未解决）**：bike-packing 和 drift-straight 的原 KVR-01 P1 捕获不存在。KVR-02 原生捕获的 schema/参考输出不同，未混合；两视频标为 MISSING。
2. **SMR 无法在当前 Replay 补丁下评价（未解决）**：CFA-01 的 SDPA 状态补丁返回空 recent，SMR 标 NOT_EVALUATED。原 MA/Cross/S64 Block IDs 仍通过对拍。
3. **导入路径复现失败（已修复）**：干净 worktree 不包含本地 vendor 模块。正式运行复用原研究环境的已核验 vendor/runtime；捕获 Manifest 对 checkpoint 和三份核心源码做 SHA-256 约束。新环境需准备相同 vendor 树。
4. **块质量 Shape 错误（已修复）**：初版归约保留二维 block 网格，后续阈值函数要求二维 `[query, block]`；已显式 flatten 并重新预检。
5. **迁移边界越界（已修复）**：合成测试发现右/下邻接条件使用 `<side` 而非 `<side-1`；已修复并由单元测试覆盖。
6. **迁移 ΔC 漏掉组大小（已修复）**：初版只比较 union 数量，曾出现迁移后 C 上升。正式 Runner 使用完整 `C(A')+C(B')-C(A)-C(B)`，每次接受严格负差，并对增量计数和总成本做全重算断言。早期 pilot 数据未用于正式结果。
7. **B6 跨 macro 标签不连续（已修复）**：组合不同 DP 来源时先 macro 内归一化，再分配全局标签；修复空组断言。
8. **CFA-01 抽样复核浮点差（保留）**：336 项中 286 项逐值相等；两个支持数组合差 1 block，Top64 配对最大浮点差 3.58e-7。未回改历史结果。
9. **正式 C 串行数值门失败（停止）**：dog F07 L2 固定候选在 τ=100% 时 Self 通过，但 S64 Block IDs 改变，最终 MA max_abs=3.4558157920837402，未通过 1e-4。正式 ABBA 与完整质量未运行。
