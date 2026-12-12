# 复现与复核

本分支从 RCR-02 固定提交继承原 runner、权重与数据身份约束。先准备同版 PC 环境、冻结 P1 所需本地权重及 vendor、DAVIS 和已验证 KVR-01/KVR-01.1 输入。原始模型、DAVIS 和捕获 tensor 留在本地。输入清单只含哈希与相对路径。旧三视频引用六视频清单中的固定文件，复核时无需重新推理。

A 仅对 bike-packing、kite-surf、goat 使用 quality.py 传递 RCR-02 参数。每视频先跑 --mode p1 和 --mode q100。运行 python quality.py controls <evidence> <private>，须三段均 PASS 才运行 --mode q75。然后 python quality.py aggregate <evidence>，以 six-video.json 的 decision 判定。evidence 是公开结果目录，private 是本地不提交的 mask、控制 tensor 与预测目录。

B 仅在 A=PASS 时执行。示例使用项目 GPU/CPU 均可用的现有 Python。源工作区提供 P1 模型和 vendor。kvr01/kvr011 为各自包含视频子目录的已有资产父路径。

```powershell
python performance.py --workspace <P1-workspace> --kvr01 <KVR01-artifacts> --kvr011 <KVR011-artifacts> --evidence <evidence>
```

performance.py 的 --summarize-only 使用既有 timing.csv 复算，保留同一 CLI 参数格式，无模型读取或计时。每个队列槽有主 MA、反馈和总区间。quality.py 的 aggregate 读取已保存逐帧 CSV 与压缩 ID 日志以汇总，无重新推理。抽样查看 selection.jsonl.gz 时，可使用 Python 的 gzip 文本流。主报告、程序、公开原始记录和数值控制的提交原字节由 MANIFEST 固定。
