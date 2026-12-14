# WR-02 复现说明

## 范围

本目录是 Issue #35 的只读科研汇报成果。没有启动模型、连接设备、重新测试或修改冻结算法。所有性能与质量结论来自 `EVIDENCE_SOURCES.json` 中的固定成果；RCR-08 的关键统计从随附原始 CSV 独立复算。

## 公开文件

- `EfficientSAM2_Weekly_Research_Report_2026-12-14.html`：20 页中文脱敏演示，双击即可离线打开。
- `REPORT.md`：六部分中文正文。
- `REPORT_SPEAKER_NOTES.md`：逐页讲述稿。
- `ADVISOR_QUESTIONS.md`：预期导师问题与回答边界。
- `EVIDENCE_INDEX.json`：图表级指标、单位、聚合和证据类型。
- `EVIDENCE_SOURCES.json`：固定 Commit、报告路径、原字节 SHA-256 与恢复状态。
- `data/`：RCR-08 小型原始 CSV/JSON 和复算结果。
- `scripts/recompute_rcr08.py`：关键配对结果的独立复算。
- `report.public.work.html`、`report.app.js`：可编辑公开演示源。
- `PUBLIC_STATIC_AUDIT.json`、`PUBLIC_BROWSER_VALIDATION.json`：验收结果。

## 复算

在本目录运行：

```bash
python scripts/recompute_rcr08.py
```

脚本断言 16 个作业、288 行逐帧记录、每作业 F7–F17 恰好 11 帧，并验证 10 组配对指标。逐轮先计算 `(source-target)/source`，再等权平均四轮；E→R 直接同轮计算，不串乘。

## 重建公开 HTML

```bash
python scripts/build_offline_report.py \
  --input report.public.work.html \
  --output EfficientSAM2_Weekly_Research_Report_2026-12-14.html \
  --app-script report.app.js \
  --manifest-output PUBLIC_BUILD_MANIFEST.json
python scripts/audit_offline_report.py \
  EfficientSAM2_Weekly_Research_Report_2026-12-14.html \
  --manifest PUBLIC_BUILD_MANIFEST.json \
  --output PUBLIC_STATIC_AUDIT.json
python scripts/extract_speaker_notes.py \
  EfficientSAM2_Weekly_Research_Report_2026-12-14.html \
  --output REPORT_SPEAKER_NOTES.md
```

## 离线浏览器验收

`validate_offline_deck.mjs` 使用本机 Chrome 和 Node.js 22+，不需要 npm 包：

```bash
node scripts/validate_offline_deck.mjs \
  EfficientSAM2_Weekly_Research_Report_2026-12-14.html \
  --output PUBLIC_BROWSER_VALIDATION.json \
  --artifacts public_acceptance
```

公开版与私有版均单独复制到空目录，以 `file://` 和浏览器离线模式打开。三种分辨率遍历 20 页，检查导航、Hash、讲述稿、图片和布局；私有版另外实际播放 H.264 视频并确认时间前进。公开版的媒体检查按脱敏设计跳过。

## 私有媒体边界

完整私有演示只保存在用户本机 `pc/outputs/issue35-private/`。其 HTML 内嵌 8 个真实图像资产和 1 个 418 帧视频；原视频、GT、预测 PNG、MP4、私有 Tensor、模型、数据集、设备身份及本机路径不进入公开归档。私有 HTML 的路径和 SHA-256 仅在 Issue 回执中交给用户。
