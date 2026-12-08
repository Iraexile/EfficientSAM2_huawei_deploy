# 复现 CAT-02A-R v3.0

依赖：Windows x64、SM120 GPU、Python3.12、PyTorch2.11.0+cu128、NumPy、g++、Triton Windows3.6.0.post26。依赖只安装到独立checkout的 `.runtime`，不提交。冻结72例manifest由上级 `cat01/evidence/capture_manifest.json` 提供；私有张量由持有人设置 `CAT01_PRIVATE_ROOT`，不在仓库中。

以下均从仓库根目录执行，python/g++应解析到已准备的环境。每次应使用新的输出目录。不得覆盖归档 evidence。

~~~powershell
python -m pip install --target .runtime triton-windows==3.6.0.post26
g++ -O3 -shared -static-libgcc -static-libstdc++ pc/structured_memory/cat02ar/planner.cpp -o pc/structured_memory/cat02ar/planner.dll
if ($LASTEXITCODE -ne 0) { throw 'planner build failed' }
python pc/structured_memory/cat02ar/smoke.py
python pc/structured_memory/cat02ar/replay.py --private $env:CAT01_PRIVATE_ROOT --out reproduced/phase2 --only 6 --rounds 8 --native --kernel chunkd
python pc/structured_memory/cat02ar/validate.py --private $env:CAT01_PRIVATE_ROOT --out reproduced/phase3
python pc/structured_memory/cat02ar/validate.py --private $env:CAT01_PRIVATE_ROOT --out reproduced/controls --controls
python pc/structured_memory/cat02ar/interleaved.py --private $env:CAT01_PRIVATE_ROOT --out reproduced/interleaved
python pc/structured_memory/cat02ar/verify.py --out reproduced/audit.json
~~~

`validate.py`读取归档calibration中的固定系数；它不重新拟合held-out样本。重新校准使用 `calibrate.py --private ... --out reproduced/calibration`，结果需单独审核，不自动替代归档系数。精确复现旧规划实现时，用 `evidence/calibration/planner_before_prefix.cpp` 编译DLL；前缀版本用 `evidence/snapshots/planner_prefix.cpp`。phase1用默认Python planner与 `--kernel original`，其原型资源参数保留。新脚本添加的CLI输出路径/诊断列不等于每个历史runner已在运行前固定Git提交；这一provenance局限在lineage记录。

仅重算统计，无需私有张量或GPU：在独立副本内运行 `analyze.py`。它重写副本中的summary，不应修改冻结归档。数学oracle需要编译的planner DLL与NumPy，验证不加载私有张量；`verify.py`当前也导入隔离runtime。完整复现需要上面的GPU/PyTorch环境。

自定义dot为tf32x3，Dense禁用TF32，均FP32输入输出；误差、原始recent和SMR差必须重新检查。测量边界、padding和批次差异以研究报告为准。
