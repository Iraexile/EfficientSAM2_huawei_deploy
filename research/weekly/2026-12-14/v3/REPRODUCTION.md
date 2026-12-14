# 第三版复现与演示说明

## 打开演示

公开脱敏版：`EfficientSAM2_Weekly_Research_Report_2026-12-14_v3.html`。

本地私有完整版：`C:\Users\hp\EfficientSAM2\pc\outputs\issue35-private\EfficientSAM2_Weekly_Research_Report_2026-12-14_v3.html`。

两版都是单文件 HTML，双击即可离线打开，无需 Python、Node、HTTP 服务或外部字体。公开版不含原视频、GT 或预测媒体；私有完整版嵌入 425 个图像资产、6 个独立 MP4 和 1 个合集。

## 操作

- `← / →` 翻页，`Home / End` 首尾，`N` 讲述稿，`F` 全屏。
- P06：点击 4/8 连通按钮，对同一集合重新执行 BFS 并着色。
- P08：切换 CAT 真实拓扑案例，点击图像放大。
- P37：选择六个视频，拖动滑块或前后逐帧；指标与图像同步。可跳转 F7 或最差帧，点击图像缩放，播放当前独立视频或合集。
- `Esc` 关闭大图、视频或讲述稿；关闭视频会暂停播放。10 fps 是离线播放速度，不是设备 FPS。

## 从可编辑源重建公开版

```bash
python make_report_v3.py
python build_offline_report.py \
  --input report.public.work.html \
  --output EfficientSAM2_Weekly_Research_Report_2026-12-14_v3.html \
  --data report-data.json \
  --app-script report.app.js \
  --media-manifest media-public.json \
  --manifest-output PUBLIC_BUILD_MANIFEST.json
python audit_offline_report.py EfficientSAM2_Weekly_Research_Report_2026-12-14_v3.html --output PUBLIC_STATIC_AUDIT.json
node validate_v2_interactions.mjs EfficientSAM2_Weekly_Research_Report_2026-12-14_v3.html --output PUBLIC_BROWSER_VALIDATION.json --artifacts public_acceptance
```

`make_report_v3.py` 按 Issue #35 固定施工稿独立生成 38 页，不覆盖前两版。`report.app.js` 包含六视频与第三版附加交互；`report-data.json` 是固定 RCR08 逐帧标量质量映射。`assets/rcr06_mean_p99.png` 由既有 RCR06 固定统计只读绘制。

## 私有资产处理边界

418 帧仅从既有六个 RCR08 MP4 按帧序号离线解码，未重新运行推理、未重新生成预测、未产生新科研指标。帧数为 dog 60、drift-straight 50、soapbox 99、bike-packing 69、kite-surf 50、goat 90，总计 418。

私有帧、MP4、含私有媒体的 HTML、私有构建清单、原始验收 JSON 和本机路径不上传公开仓库。公开归档只包含脱敏 HTML、公开机制图、标量数据、截图总览、验收摘要与复现文档。

## 验收范围

- 两版静态审计均 PASS：38 页、116 个唯一 ID，无重复 ID、无外部依赖、无残留占位符、无本地绝对资源路径。
- 公开浏览器验收 PASS：136 项 PASS、4 项 SKIP；私有浏览器验收 PASS：158 项 PASS、2 项 SKIP。
- 两版均在空目录、断网 `file://` 下，以 1920×1080、1600×900、1280×720 检查全部 38 页。
- 私有版 425 个图像资产和 7 个视频均实际解码；六视频首末帧、指标、播放、暂停、seek、关闭、缩放及第三版控件均通过专项测试。
- 两版 HTTP/HTTPS 请求、控制台异常、Promise 与运行时资源错误均为零。
- 无头模式不声称真实窗口全屏测试通过，对应项保留 SKIP。
- `STORYBOARD_ACCEPTANCE.md` 记录 38 页逐页语义复核；`STORYBOARD_CONTACT_SHEET.jpg` 为公开实际渲染截图总览。
