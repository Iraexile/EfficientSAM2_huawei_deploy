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

---

# v4 Final 完整报告复现说明

## 打开

公开脱敏版：`EfficientSAM2_Weekly_Research_Report_2026-12-14_v4_final.html`。

本地私有完整版：`C:\Users\hp\EfficientSAM2\pc\outputs\issue35-private\EfficientSAM2_Weekly_Research_Report_2026-12-14_v4_final.html`。

完整报告共38页：26页主线与12页技术附录。顶部“技术附录”进入附录。真实视频位于P25，逐帧质量曲线位于P38。曲线支持视频、J/F/J&F、方案以及绝对值/相对SCMA差值切换；E缺失序列显示DEFERRED。

## 重建公开版

```bash
python make_v4_final.py
python build_offline_report.py --input report.v4final.work.html \
  --output EfficientSAM2_Weekly_Research_Report_2026-12-14_v4_final.html \
  --data report-data.json --app-script report.final.app.js \
  --media-manifest media-public.json --manifest-output PUBLIC_FINAL_BUILD_MANIFEST.json
python audit_offline_report.py EfficientSAM2_Weekly_Research_Report_2026-12-14_v4_final.html \
  --manifest PUBLIC_FINAL_BUILD_MANIFEST.json --output PUBLIC_FINAL_STATIC_AUDIT.json
node validate_v4.mjs EfficientSAM2_Weekly_Research_Report_2026-12-14_v4_final.html \
  --output PUBLIC_FINAL_BROWSER_VALIDATION.json --artifacts public_final_acceptance
python ../v3/extract_speaker_notes.py EfficientSAM2_Weekly_Research_Report_2026-12-14_v4_final.html \
  --output FINAL_REPORT_SPEAKER_NOTES.md
python make_final_artifacts.py
```

私有版使用相同工作源、数据与应用脚本，将输出与清单路径切换到本地授权目录，并使用本地 `media-private.json`。该清单和私有媒体不上传公开仓库。

## 固定哈希

- 公开HTML SHA-256：`915e66a2374b7c0c69bb92c2ebf8c128d5b3fc55639892e931161760bf330038`
- 私有HTML SHA-256：`898a8d72c3ffef2e3417d7f1eca10950e53cde7d7c7443c8634af4f1e8c2f6ed`
- 公开验收：142 PASS / 3 SKIP；私有验收：164 PASS / 1 SKIP。

所有科研数据只读复用固定报告与既有真实媒体；本轮未运行科研实验。
