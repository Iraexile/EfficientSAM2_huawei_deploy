# CAT-00V 浏览入口

首选打开 **[离线浏览器](index.html)**：依次选择视频、对象和分页，可打开对应四层 GIF、视频总览及每层时间频率热力图。无需网络或本地服务。

## 目录

- `CAT00V_REPORT.md`：覆盖审计、定性观察、代表案例及研究边界。
- `REPRODUCE.md`：生成方法、编码规则和复现命令。
- `figures/per_frame/<video>/object_<id>/page_XXXX.png`：全量分页图；每页最多 4 个真实观测帧 × 4 层。
- `figures/animations/<video>__o<id>.gif`：61 个 video/object 的四层时间动画。
- `figures/summary/heatmaps/<video>/object_<id>__layer_<n>.png`：244 张时间平均频率热力图。
- `figures/summary/video_overviews/<video>.png`：30 个视频的首／中／末观测帧总览，覆盖全部对象和四层。
- `figures/summary/representative/`：按 CAT-00 统计预先确定的紧凑、碎片化、Row-run、时间变化案例。
- `figures/summary/global_layer_<n>_frequency.png`：全 Val30 分层频率图。

## 可追溯索引

- `evidence/event_index.csv`：14,228 条事件到分页图、页内位置、动画、热力图及源 ID SHA-256 的映射。
- `evidence/source_audit.json`：30 视频源文件哈希、理论覆盖、CAT-00 键对齐和全量像素反校验。
- `evidence/navigation.json`：全部分页、动画和热力图索引。
- `evidence/representative_cases.json`：代表案例的确定性选取规则及精确事件键。
- `evidence/qualitative_analysis.json`：定性报告使用的描述统计及反例列表。
- `evidence/artifact_manifest.json`：交付文件字节数与 SHA-256。

所有图均来自 **Phase-B P0 / FP32 / U50-S64** 选择 ID。颜色不表示注意力权重；这些材料不证明分割质量、缓存命中、物理连续性或性能收益。
