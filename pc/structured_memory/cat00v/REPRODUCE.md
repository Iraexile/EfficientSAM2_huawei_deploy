# CAT-00V 复现说明

## 固定输入

- CAT-00 档案 Commit：`ef3b0755dd73475fe58a8f9646f7cbaa2aaedf7a`
- Phase-B 科研来源 Commit：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`
- 原始记录：`pc/structured_memory/v3_practical_u50/results/phase_b/raw/val/U50-S64/<video>/selection_events.json`
- CAT-00 对照证据：`pc/structured_memory/cat00/evidence/`

输入为 **Phase-B P0、FP32、U50-S64** 的条件帧选择 ID。生成过程不加载模型、不读取 DAVIS 原图、不运行推理或性能实验。

## 生成

从仓库根目录执行：

```powershell
python pc/structured_memory/cat00v/generate_cat00v.py
python pc/structured_memory/cat00v/verify_artifacts.py
```

依赖：Python 3.12+、NumPy、Pillow。所有输出写入本目录。`index.html` 与 `data.js` 可直接通过 `file://` 离线使用，无 CDN、网络请求或服务依赖。

## 编码与验证契约

- 网格为 16×16；Block ID `b` 映射到 `(row=b//16, col=b%16)`。
- 每条事件必须含 128 个升序、唯一、范围 `[0,255]` 的 ID。
- ID 哈希为 `SHA256(struct.pack("<128q", *block_ids))`。
- 分页图每页最多 4 个真实观测帧，每帧四层；无缺帧补值或插值。
- 生成器重新打开每张分页图，对全部 `14,228 × 256 = 3,643,968` 个格子中心像素与原始 ID 矩阵逐一比较。
- 四邻域分量的编号按未访问 Block ID 的升序起点、深度优先搜索确定；分量列表按首次发现顺序。最大分量并列时保留最早发现者。颜色仅区分分量，不表示注意力权重或重要性。
- 动画按真实 frame ID 升序；时间频率热力图的分母为该对象实际观测帧数。

## 公开边界

仅归档选择 ID 派生图、脱敏索引、统计和报告。不包含 DAVIS 原帧、模型、私有张量、凭证或本机绝对路径。选择分布不能单独证明缓存命中、物理地址连续性、分割质量或加速收益。
