# CASM SM3-A 验收报告

日期：2026-11-28。范围：源码审查、已有P0/P1真实Trace统计、CPU/NumPy数学原型、PC CUDA有限Attention Replay。未连接Mate 80、未运行新Vulkan/FlashAttention/Query实验，未提交或推送。

## 数据与复核

已有要求中的历史报告均存在；P2-B只有一个当前文件，其内容已标为v2，未找到独立保留的v1修订文件。P0/P1 Trace均存在；没有重新生成历史数据。实际读取普通Base/普通Bypass Predictor路径，Mem Filter未开启。完整源/输入SHA清单见 `assets_sha256.json`。当前工作区含先前大量未提交内容，CPU与K01 tag仍指向原始SHA，新增工作仅在本目录。

分析样本为两种策略×16个Memory帧（生成时刻g=2..17、实际Memory f=g−1）×4层；单对象、单视频18帧。不是跨视频总体结论。`final_summary.json`提供各层数量、pairwise交集/Jaccard、访问1..4层比例、并集、容量差异的mean/median/min/max及最差Frame ID；CSV保留逐帧细节。

| 指标 | Top-K | MTP |
|---|---:|---:|
| 四层并集mean/median | 481.94 / 480 | 1592.88 / 1600 |
| 并集min..max | 459..523 | 1532..1657 |
| 并集/4096均值 | 11.77% | 38.89% |
| feature理论载荷减少均值 | 88.23% | 61.11% |
| m/n均值 | 1.695 | 1.520 |
| 四层交集均值 | 26.44 | 55.31 |
| 实际非空签名组数量 | 14..15 | 10..13 |

Top-K 16帧×4层全部验证每层204，且每帧204<=n<=816。MTP使用实际选中数，未套用该界。表中压缩率只针对可压缩历史帧feature，不是整个模型或GPU内存收益。

## 布局结果

以下为每个Memory帧四层连续区间数之和的均值；逻辑读取token集合相同。

| 布局 | Top-K | MTP |
|---|---:|---:|
| A Dense | 322.44 | 1027.44 |
| B ID升序Union | 208.00 | 408.19 |
| C Window4 Union | 206.94 | 420.81 |
| C Window8 Union | 210.69 | 434.81 |
| C Window16 Union | 207.06 | 432.38 |
| D Binary Signature | 14.50 | 11.06 |
| E Gray Signature | 8.00 | 7.25 |
| F 四层独立数组 | 4.00 | 4.00 |

Top-K全部16帧Gray都达到离线最优8；MTP全部16帧比Held–Karp最优多1，平均最优6.25 vs Gray7.25。Gray相对Binary减少约44.8%/34.5%区间，仍不证明延迟改善。F用重复token存储换连续读取；其与Union的容量差异逐帧保留。Strict Order恢复可能重新引入离散读取或额外Scatter，不能只算物理区间减少。

## 数学与数值Oracle

- 1024个Strict feature/position/Token ID恢复检查全部逐位通过；A–F及三个空间窗口布局均未漏选、重复或引入额外token（F跨层重复为有意设计）。
- 真实P1 Replay覆盖Top-K/MTP×frame7/17×4层共16个输入：16次原始模块与保存P1输出一致，16次相同数学身份实现一致；6种布局的96次置换Attention检查以及96次最近帧score检查，合计224项全部满足原始容差，无NaN/Inf。
- 最大绝对误差1.3709068298339844e−6；最大相对误差可能受reference接近0放大，逐样本值保存在CSV；采用绝对+相对原容差，没有调整阈值。
- K/V在原始空间RoPE之后同步置换，强制首帧、最近帧和对象指针尾部保持原序；最近帧score逐token比较通过，重建Top-K/MTP mask无变化。仅验证代表Replay，未证明所有视频/后续闭环bitwise一致。
- 独立脚本包含小集合暴力TSP、全15组R=8、随机集合布局和区间公式验证；同时162次核对跨预测时刻相同Frame ID的feature未变化。最终检查计数见 `validation_result.json`。

## 八项最终判断

1. **并集压缩是否安全？** 固定四层集合足够恢复所需token；生命周期只在P0的受限前向epoch成立。交互/逆向/过滤变体统一BLOCKED。
2. **何时安全？** mask在g描述g−1；非Prompt帧f最早在预测 `max(7,f+2)` 前，且完整读已完成、无飞行引用、epoch与四层映射验证成功。不是mask刚生成就删除Dense。
3. **共享是否有依据？** Top-K/MTP m/n约1.695/1.520，确有跨层重叠与载荷节省依据；样本量仍有限。
4. **Gray能否减少区间？** 相对Dense/Binary明显减少逻辑区间，具体如表；未测手机区间合并后的开销。
5. **离最优多远？** Top-K零差距；MTP每帧+1区间。离线DP不作为在线部署必要条件。
6. **能否摊销？** 存在有限空间，但没有设备证据：每帧最多5次，完整观测平均4次，部分仅1次；build/迁移/严格顺序恢复必须小于累计read节省。
7. **SM3-B候选？** B_union作为简单精确控制，E_gray作为主研究候选，F作为重复存储连续访问参考。优先受限前向epoch与页式Compact子分配，不全面重写Vulkan系统。
8. **风险？** 通用Predictor仍保留历史、重新Prompt/逆向可再次完整读取；时间位置编码动态变化；迁移时双份峰值；只有少数复用机会；严格顺序恢复成本；非融合SDPA本身占时；其他输入上FP32误差可能触发后续mask变化；无DRAM/cache实测。

## 图与产物

![四层集合重叠](overlap.png)
![访问签名分布](signature_distribution.png)
![布局连续区间](layout_ranges.png)
![活动空间Memory逻辑载荷](lifecycle_storage.png)

输出含四份主文档、七份要求CSV、补充原始Attention CSV、storage/cost CSV、数学源码、独立验证脚本、日志和SHA清单。`replay.log`保留首轮现有einops依赖读权限错误；后续重试仅开放本机已有依赖读取后完成，未安装或下载依赖。绘图复用本机已有matplotlib。

## 复现

在项目根目录依次执行（输出仅写本目录）：

```powershell
./experiments/run_python_args.ps1 pc/structured_memory_v2/analyze.py
./experiments/run_python_args.ps1 pc/structured_memory_v2/replay.py
./experiments/run_python_args.ps1 pc/structured_memory_v2/summarize.py
./experiments/run_python_args.ps1 pc/structured_memory_v2/validate.py
```

Replay需要PC CUDA与原权重；绘图库读取路径记录于summarize.py，换环境需相同依赖。旧资产缺失应报错，不允许静默换数据。SM3-A完成于此，等待审核，不自动进入SM3-B。
