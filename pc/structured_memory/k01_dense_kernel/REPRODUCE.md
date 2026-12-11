# K-01 复现说明

## 边界

仅复现单头 Dense Self Attention：post-RoPE Q/K/V `[1,1,4096,256]`、FP32、`scale=1/16`。不包含 Output Projection、Cross Attention、FFN、SMR、完整 MA、视频因果推理或 E2E。真实输入来自既有 CFA-02 P1 Replay，不含原生 B2；公开仓库只保存输入身份和 SHA-256，不保存 Tensor。

## 环境与输入

- PyTorch 2.11.0+cu128，CPU 4 intra-op threads、1 inter-op thread。
- GPU 实验使用 CAT-02A-R 已有 Triton 运行时，自定义 `tl.dot(input_precision="ieee")`，成熟后端禁用 TF32。
- 将私有输入目录传给 `--private`；需要 `dog_F07_L0.npz`、`dog_F07_L2.npz`、`dog_F07_L3.npz`、`kite-surf_F07_L2.npz`、`kite-surf_F07_L3.npz`，各含连续 FP32 `q/k/v`。
- 命令中的 Python、私有输入和工具链位置由执行者提供，不写入公开配置。

## CPU

```bash
python pc/structured_memory/k01_dense_kernel/src/run_cpu.py \
  --private /private/cfa02/run_ab \
  --out pc/structured_memory/k01_dense_kernel/results/cpu_scan --scan

python pc/structured_memory/k01_dense_kernel/src/run_cpu.py \
  --private /private/cfa02/run_ab \
  --out pc/structured_memory/k01_dense_kernel/results/cpu_formal \
  --scan-summary pc/structured_memory/k01_dense_kernel/results/cpu_scan/summary.json
```

CPU 自定义实现是 Host 编排代理，不是原生 C++ Kernel 内部调度。每候选每样本三轮 ABBA，每个字母一次完整调用；保留全部原始槽位。显式 Dense 是数值参考及候选，成熟基线是实际 CPU SDPA。

## GPU

先设置 `K01_TRITON_ROOT` 指向已有 Triton `.runtime`，`K01_TRITON_CACHE` 指向可写私有缓存，然后运行：

```bash
python pc/structured_memory/k01_dense_kernel/src/run_gpu.py \
  --private /private/cfa02/run_ab \
  --out pc/structured_memory/k01_dense_kernel/results/gpu_scan --scan

python pc/structured_memory/k01_dense_kernel/src/run_gpu.py \
  --private /private/cfa02/run_ab \
  --out pc/structured_memory/k01_dense_kernel/results/gpu_formal \
  --scan-summary pc/structured_memory/k01_dense_kernel/results/gpu_scan/summary.json
```

输入在计时前驻留 GPU；每轮记录 CUDA Event 与同步 Wall。新增分配、partial、merge 和同步计入候选，H2D 不计稳态；编译/初始化不计稳态。初次默认流水线的共享内存失败单独保留，正式尝试固定 `num_stages=1,num_warps=8`。

## 派生统计与证据清单

```bash
python pc/structured_memory/k01_dense_kernel/src/summarize.py \
  --root pc/structured_memory/k01_dense_kernel
```

`timing.csv` 是不可删样本的原始记录；`paired_stats.json` 是逐 Case/逐轮派生结果；`MANIFEST.json` 在报告完成后最后生成。若修改任一证据文件，应重新生成 Manifest 并产生新 Commit，不覆盖历史结论。
