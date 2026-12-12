# RCR-02 复现与证据

固定代码来自本提交的 P1 源码目录、CFA-00 和 RCR-01。另需既有 PC 工作区的 Efficient-SAM2 vendor、p0_smr_trace.py、已匹配的 sam2.1_hiera_tiny.pt、DAVIS evaluator 与其依赖，以及 DAVIS JPEGImages/480p 和 Annotations/480p。所有相关原字节身份见 evidence/inputs.json。数据、模型、私有预测和控制 tensor 不在仓库。Windows 环境使用已安装 PyTorch 2.11.0+cu128、Pillow、NumPy 及 evaluator 的 OpenCV。这里的运行没有 SAM2 可选 CUDA _C 扩展，三个对照条件共享同一回退。

在本目录执行以下 PowerShell。将参数路径设为既有工作区和新的私有输出目录。Python 应能导入同一个 GPU 环境。由 run.py 以目标 Checkout 中的固定 P1 runner 执行，工作区参数仅供读取本地依赖。如既有虚拟环境解释器已迁移，可以将既有 site-packages 绑定到同 Python 次版本的可用解释器。

```powershell
$common = @('--workspace',$workspace,'--dataset',$davisRoot,'--private',$private,'--public',$evidence)
$videos = 'dog','drift-straight','soapbox'
foreach ($video in $videos) {
    python run.py @common --movie $video --mode p1
    python run.py @common --movie $video --mode q100
}
python summarize.py --root $evidence --private $private --stage control
# 仅在 control exit 0 后运行 A。
foreach ($video in $videos) { python run.py @common --movie $video --mode q50 }
python summarize.py --root $evidence --stage A
# 仅在 A 的 decision 为 B 时运行 B。
foreach ($video in $videos) { python run.py @common --movie $video --mode q75 }
python summarize.py --root $evidence --stage B
# 仅在 B 的 decision 为 C 时对其 layer_video 做以下四次。
foreach ($layer in 0..3) { python run.py @common --movie $layerVideo --mode q75 --layer $layer }
python summarize.py --root $evidence --stage C
```

基线独立走完整视频。Q100 独立走 F0–F7，包含 F7 四层集成控制。runner 校验阶段完成与 shape、逐视频比对，外部循环在每条命令非零退出时停止。每次运行使用新 predictor 和首帧对象 1 提示，其他 GT 只由后置 evaluator 使用。soapbox 原始标注有多个对象，公开分数只评对象 1。

复核只需运行已达到阶段的 summarize.py，无需再次运行模型。逐帧原始指标和差异计数在 frames.csv，形状及投影次数在 self_shapes.csv，有序选择在 selection.jsonl.gz。后者是 gzip 压缩的逐行 JSON，字段包含 S64 block ID、SMR Top-204 原始排序、实际布尔 mask 的源顺序和 FIFO Gather 源索引。controls.json 含私有 tensor 比较的最大偏差和超阈值数量。输入清单按文件哈希固定，无私有绝对路径。历史方法偏差在 preflight.json，未纳入正式结果。
