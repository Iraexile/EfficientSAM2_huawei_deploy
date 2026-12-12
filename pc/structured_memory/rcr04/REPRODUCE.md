# RCR-04 复现与继续点

公开目录以 RCR-03 为父提交，native 文件从 B2 固定底座的 KVR-02 R0 路径复制，只新增每帧释放已有图缓存的资源修复。该修复已编译，原生正确性待验。q75_self.py 与 export_q75.py 是本轮 F7 最小导出实现。

准备同版 P1 工作区、现有 KVR-02 源码/本地捕获、PyTorch 2.11 FP32、NumPy、ONNX 和 ORT，再执行以下命令。输出目录应属于本地私有资产范围。

```powershell
python export_q75.py --workspace <P1-workspace> --kvr <KVR02-root> --out <private-export>/q100/S07 --mode q100
python export_q75.py --workspace <P1-workspace> --kvr <KVR02-root> --out <private-export>/q75/S07 --mode q75
```

既有 Linux MindSpore Lite 2.11 converter_lite 用 --fmk=ONNX --modelFile=<onnx> --outputFile=<prefix> 转换。转换记录保留模型原字节身份，实际设备未运行候选。

src/app_adapter.py 复用已有应用适配器，通过 RCR04_APP_WORKSPACE 指定含合法签名配置的现有 HarmonyOS 应用工程。适配器会备份其接触的文件，构建结束应执行 --restore 并核验备份哈希。构建进程需要已安装 DevEco JBR 的 bin 路径和 DEVECO_SDK_HOME。签名当前被过期的应用证书阻塞，合法有效配置恢复后才能生成测试 HAP。

首先确认修复底座对 dog F0–F17 能可靠完成，再对同输入原生 A/Q100 做图级和 F0–F7 集成对拍，之后检查 Q75 真实执行形状、同状态实现语义及前七帧状态。此后按 Issue #30 的 B、C 门继续。当前证据不足以构造公平性能样本，不能将部分基线数据用于 Q75 收益比较。
