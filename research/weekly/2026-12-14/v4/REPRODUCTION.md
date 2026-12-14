# v4 视觉校准样稿复现说明

## 打开

公开脱敏版：`EfficientSAM2_Weekly_Research_Report_2026-12-14_v4_calibration.html`。

本地私有完整版：`C:\Users\hp\EfficientSAM2\pc\outputs\issue35-private\EfficientSAM2_Weekly_Research_Report_2026-12-14_v4_calibration.html`。

双击即可离线打开，无需服务、Python、Node或外部字体。公开版不含私有视频帧；私有版内嵌418帧和7段既有真实视频。

## 操作

`← / →` 翻页，`Home / End` 首尾，顶部按钮跳章节，`N` 讲述稿，`F` 全屏。P07可选择六视频、逐帧/滑块、F7/最差帧、图片缩放、独立视频和合集；`Esc`关闭模态框并暂停视频。

## 重建

```bash
python make_v4.py
python build_offline_report.py --input report.v4.work.html \
  --output EfficientSAM2_Weekly_Research_Report_2026-12-14_v4_calibration.html \
  --data report-data.json --app-script report.app.js \
  --media-manifest media-public.json --manifest-output PUBLIC_BUILD_MANIFEST.json
python audit_offline_report.py EfficientSAM2_Weekly_Research_Report_2026-12-14_v4_calibration.html --output PUBLIC_STATIC_AUDIT.json
node validate_v4.mjs EfficientSAM2_Weekly_Research_Report_2026-12-14_v4_calibration.html --output PUBLIC_BROWSER_VALIDATION.json --artifacts public_acceptance
```

`make_v4.py` 直接读取用户参考HTML及上周原件确定的组件；P03/P05/P06保留参考样稿实际页面，P01/P02/P04/P07用同一组件体系实现。私有媒体清单及原始验收JSON不上传公开仓库。
