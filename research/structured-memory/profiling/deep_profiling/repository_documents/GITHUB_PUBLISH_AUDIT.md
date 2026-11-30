# GitHub 仓库接入前审计

审计日期：2026-11-24（Asia/Shanghai）。本地：`C:/Users/hp/EfficientSAM2`。
目标：[Iraexile/EfficientSAM2_huawei_deploy](https://github.com/Iraexile/EfficientSAM2_huawei_deploy)。

## 结论

**历史保留式接入在技术上可行，但当前不建议直接向 Public 仓库推送全部历史。**

- 本地 CPU、GPU 最小验证和 K01 严格验证历史、分支、Tag 均存在，K01 的提交和 Tag 精确对应。
- 远程不是空仓库，实际已有 **2 次** README 提交；本地和远程提交集合没有交集，需要显式合并不相关历史。
- 没有本地根目录 README，当前不预期 README 同路径冲突。
- 全部可达历史没有50MiB或100MiB大blob；抽查和大文件清单确认忽略规则有效。
- **旧提交已经跟踪原始系统日志和布局快照，包含网络地址和其他应用包名。** Public 发布前必须复核这些历史内容。仅修改当前文件或 `.gitignore` 不能让历史内容不被公开。
- 正在进行的21图实验仍有未提交修改和被忽略的二进制结果，不能只备份Git便认为所有实验数据已保存。

本次只执行本地只读Git/文件检查、GitHub GET接口读取，并新增本审计文档。未配置origin、未fetch、未提交、未merge、未push、未修改实验源码或忽略规则；未初始化、删除、reset、rebase或改写历史。后台既有实验服务可能继续写日志，本报告是审计时点快照。

## A. 本地 Git 状态

已执行：`git status --short`、`git remote -v`、`git branch -avv`、`git log --oneline --graph --decorate --all`、`git tag -n`，以及只读对象大小、完整可达blob内容和忽略规则检查。命令使用单次 `-c safe.directory=C:/Users/hp/EfficientSAM2`，未修改全局或本地Git配置。

### 分支与完整提交链

| 引用 | 完整SHA | 说明 |
|---|---|---|
| `experiments/offline-hardware-probes`（当前） | `1307c725674171579ef45dee0ff87b2fe2d2c18a` | K01严格GPU验证 |
| `master` | `5d3d33de0d157ca4587f99bfacf06735bb109afc` | CPU原始基线 |

共5次可达提交，单一根提交：

```text
1307c72  K01完整612张量验证（HEAD）
716bed3  Maleoon Vulkan最小真机计算
5ddc087  换行规范与原始证据字节保留
c418534  离线探针、CPU审计与K01转换准备
5d3d33d  原CPU工程和实验结果基线（根）
```

`1307c72` 的祖先链包含全部上述历史。当前没有本地main，没有remote-tracking分支；`git remote -v`输出为空，即尚未配置任何远程。

### 全部本地 Tag

| Tag | 指向 |
|---|---|
| `cpu-baseline-20261124` | `5d3d33de0d157ca4587f99bfacf06735bb109afc` |
| `offline-ready-20261124` | `c4185345d272735db3a2cd37edda586e47321f58` |
| `offline-preparation-complete-20261124` | `5ddc087550f472a207452b88ecb4809067e33871` |
| `k01-strict-gpu-verified-20261124` | `1307c725674171579ef45dee0ff87b2fe2d2c18a` |

均为直接指向commit的轻量Tag。**必须原样保留，不重新创建或移动已有Tag。**

### 未提交成果

暂存区为空，工作区不干净。已跟踪的修改有：

- `entry/src/main/cpp/gpu_bridge.cpp`
- `entry/src/main/module.json5`
- `entry/src/main/resources/base/profile/main_pages.json`

另有批量GPU入口、通用执行器、准备/清点/服务脚本及suite日志、清单尚未跟踪，包括：

```text
entry/src/main/ets/gpuprobe/GpuSuiteAbility.ets
entry/src/main/ets/pages/GpuSuite.ets
experiments/derive_gpu_graph.py
experiments/gpu_suite_server.py
experiments/inventory_gpu_suite.py
experiments/prepare_gpu_suite.py
experiments/native/gpu_graph.cpp
experiments/native/suite_rope_layout.h
experiments/logs/suite_build*.txt
experiments/logs/suite_inventory.json
experiments/logs/suite_prepare.txt
experiments/logs/suite_server.txt
```

`experiments/artifacts/gpu-suite/` 中的转换模型、各图原始运行日志与GPU输出属于忽略文件，不会被普通Git提交或bundle保存。21图阶段仍在推进，未完成最终汇总和提交；不能视为已在1307c72中保存。本审计文档本身也是新文件，尚未提交。

## B. 远程检查

通过GitHub连接器的只读GET核查仓库、branches、main完整提交列表、README和当前树；未将远程对象写入本地 `.git`。

- Public：`private=false`，`visibility=public`。
- 默认分支：`main`；branches接口目前仅返回main，`protected=false`（该字段不是完整规则审计）。
- 克隆地址：`https://github.com/Iraexile/EfficientSAM2_huawei_deploy.git`。
- 当前main：[`482ec3493925520f4b64f5fb627c9514785edfa5`](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/commit/482ec3493925520f4b64f5fb627c9514785edfa5)，消息 `Update README.md for better readability`。
- 其唯一父提交：[`bd9b719d3c934e69e2eeb7b63c900f9f63557e5d`](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/commit/bd9b719d3c934e69e2eeb7b63c900f9f63557e5d)，`Initial commit`，无父提交。
- main树 `360e161116015742c05f770d58a6b44d127785ab`，递归树结果未截断，仅有 `README.md`。
- [README](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/blob/main/README.md)：320字节，blob `ca8957903cc4005823124298ce4d64f71bfc6cde`；内容介绍Mate80部署和CPU/GPU/NPU路线。

远程README中的路线说明不是已完成实验的证明，尤其不能据此称NPU已验证成功。后续可经批准补充真实状态，本次没有修改。

### 共同祖先与冲突判断

远程main的完整可达集合为上述2个commit，本地所有引用的完整可达集合为上述5个commit，交集为空，**不存在共同祖先**。这个结论来自完整提交集合和父关系比较，不是仅凭“两个根不同”推断；也未为执行 `merge-base` 而fetch对象。

本地根目录没有 `README.md`，历史仅有 `experiments/evidence/mobi/README.md` 等不同路径的README。远程当前树仅一个根README，因此现有树没有同路径文件重叠，预计可以保留远程README而无需冲突解决。但本次未试合并，未来双方新改动仍可能改变结果；执行接入前必须重新读取远程SHA和工作区状态。

## C. Public 发布安全检查

### 大文件与历史对象

检查了 `rev-list --objects --all` 列出的完整可达历史，并通过 `cat-file --batch-check` 获取对象真实大小，而非只检查当前工作区。

| 项目 | 结果 |
|---|---:|
| 历史唯一blob数 | 224 |
| 唯一blob未压缩合计 | 4,951,130字节 |
| ≥50MiB历史blob | 0 |
| ≥100MiB历史blob | 0 |
| 最大历史blob | 1,413,542字节，hilog_nnrt.txt |

同一blob可被多个路径/提交复用，上述对象数和合计不是工作树逐文件累加。

补充工作区元数据扫描（排除`.git`、虚拟环境、node/oh_modules、third_party_skills及常见缓存）发现201个≥50MiB文件，其中145个≥100MiB，合计约33.19GB。**这些文件逐一用NUL分隔的 `git check-ignore --stdin -z` 验证，全部已忽略**；未发现未忽略的大文件。该扫描不声称覆盖被明确排除的缓存目录。

其中包括权重、ONNX/MS、转换中间产物、HAP、工具包及CUDA wheel。示例：K01诊断HAP约1.35GB，两个PyTorch wheel约2.75GB/2.53GB，显卡安装包约1.04GB。它们存在磁盘上不意味着会随Git历史发布。

GitHub常规Git对大于50MiB文件警告，大于100MiB文件阻止推送，见[官方文件大小说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)。本次没有此类历史对象阻碍。

### 忽略规则与 LFS

当前规则排除：

- `.p12/.p7b/.pfx/.pem/.key/.cer/.keystore/.jks`、`.env*`、根签名配置和local.properties。
- 权重、ONNX、MS、BIN、NPY/NPZ、HAP、动态/静态库、依赖工具包。
- `pc/golden*`、device_vectors、outputs、vendor、虚拟环境、wheels等。
- `experiments/artifacts/` 和部分明确命名的原始真机日志。

根签名配置、checkpoint、ONNX、设备输入BIN和签名HAP的实际路径都通过忽略检查；当前跟踪清单中没有模型/权重/BIN/HAP等上述二进制后缀。

`.gitattributes` 未启用LFS过滤器，HEAD未检出标准LFS指针；PATH中未发现git-lfs。**当前发布代码与小型结果不需要LFS**。未来确需发布大型数据时，先决定授权、可公开性、配额和存储方式，再选择LFS或外部制品存储。不要运行LFS历史迁移，它会改变已有提交SHA。Git也不能替代被忽略数据的独立备份。

### 凭据扫描结果及限制

对全部可达blob做了高置信格式与赋值模式检查：私钥标头、GitHub token、AWS access ID、带凭据URL及密码/token/key字面量赋值；DOCX额外展开XML检查。结果：未检出候选；未发现跟踪的签名密钥/证书/.env文件。未输出任何密钥内容。

这是规则扫描，**不是无泄密保证**：没有专用gitleaks结果；图片/OCR、嵌入附件、混淆或未知格式凭据不在此次能力范围。文档作者元数据、路径、账户名和设备信息还应人工复核。根签名配置即使忽略，也不能据此推断其他文档一定没有复制过敏感信息。

### 已确认的公开隐私风险

以下文件已进入旧历史，且在pc和handoff下各有副本：

```text
pc/device_results/hilog_nnrt.txt
pc/device_results/hilog_tail.txt
pc/device_results/layout.json
pc/device_results/layout2.json
pc/device_results/layout_npu.json
handoff/device_results/ 下同名文件
```

类别统计（只报告类别，不复制具体值）：每份hilog_nnrt出现188处IPv4形式和3819处应用包名形式；hilog_tail分别4处、4080处。计数可能包含重复/系统条目，不能解读成唯一设备或应用数。布局快照也含包名。它们具有网络环境、系统活动或应用使用信息的公开风险。`pc/curl_args.txt` 同样已跟踪，规则扫描未发现凭据候选，仍应确认其用途和内容。

**新增忽略规则、普通删除提交或只推K01 Tag均不能屏蔽这些旧内容：K01 Tag可达CPU根提交。** 若人工复核发现不宜公开的信息，“完整原历史公开”和“历史内容不公开”无法在不改历史的前提下同时满足。

因此需要先选定：

1. 复核全部待公开历史，明确接受可公开的网络/设备/系统日志信息后，才发布原分支与Tag；或
2. 原完整历史只保留本地及合适的私有备份，Public仓库另行发布脱敏内容；原始1307c72及Tag仍保留，但不能宣称其原样公开后没有旧日志。若需要这种方案，需重新确认公开历史范围。

本次不执行任何脱敏删除或历史改写。仓库尚未提供项目LICENSE，第三方 `experiments/evidence/mobi/` 文档和源码片段的来源、许可证与NOTICE也应在公开前确认。

## D. 推荐接入方案（以下均为待批准操作，未执行）

### 1. 先固定成果和发布范围

- 等现有测试处于稳定时点，保留原始二进制/日志的独立备份；Git bundle只含Git对象，不含未跟踪、忽略文件。
- 单独审核并提交21图实验源码和可公开小型结果，使用明确路径暂存，不使用无差别 `git add .`。本报告也由用户决定何时提交。
- 核对1307c72、CPU基线以及4个Tag的SHA，保存不变。不要以新提交替换、重建旧Tag。
- 先解决上述Public历史隐私决策；未经确认，不推历史分支或任何可达旧日志的Tag。

### 2. 通过授权后才关联 origin

确认仍无origin后，计划使用：

```powershell
git remote add origin https://github.com/Iraexile/EfficientSAM2_huawei_deploy.git
git fetch origin
```

若届时origin已经出现，先核对地址，不自动覆盖。fetch会写Git对象与引用，本次没有运行。认证使用凭据管理器或连接器，不把Token写进URL、脚本或报告。

### 3. 在独立集成分支保留两边历史

审核提交并清洁工作区后，推荐从实验分支建立新的发布集成分支，不移动master、实验分支或旧Tag：

```powershell
git switch -c publish/integrate-main experiments/offline-hardware-probes
git merge --allow-unrelated-histories --no-ff --no-commit origin/main
```

停在合并提交前审核暂存内容，保留远程README。预计没有同路径冲突；若有冲突，逐文件解决，不能整体选择ours/theirs掩盖差异。审核后再创建普通合并提交。得到的合并提交同时包含本地最新实验历史和远程main历史，旧提交SHA全部不变。

普通合并完成后应验证 `origin/main` 和1307c72均为集成分支祖先，确认README仍存在、旧Tag未移动，重新跑发布安全检查。若远程README又有新提交，先fetch并普通合并，再检查；不强推。

### 4. 明确推送必要引用

只有Public历史审核放行、合并完成并获批准后，才计划先dry-run，再执行明确refspec。例如可把集成分支同时发布为同名分支和远程main：

```powershell
git push --dry-run origin publish/integrate-main:refs/heads/main
# 上述审核通过后，才执行对应的正常push
git push origin publish/integrate-main:refs/heads/main
git push origin experiments/offline-hardware-probes:refs/heads/experiments/offline-hardware-probes
git push origin master:refs/heads/master
git push origin publish/integrate-main:refs/heads/publish/integrate-main
git push origin refs/tags/cpu-baseline-20261124 refs/tags/offline-ready-20261124 refs/tags/offline-preparation-complete-20261124 refs/tags/k01-strict-gpu-verified-20261124
```

由于合并提交包含远程main，更新main是正常快进；如被拒绝就停下核对，不使用force。也可先推集成分支再用普通merge PR进入main；若目标是让main同时保留原历史，不使用squash/rebase式合并。

明确列出4个现有Tag是为了避免未来新增的内部Tag被无意公开；`--follow-tags`不会自动包含这些轻量Tag。不要使用 `--mirror`。推送后逐项核对远程SHA和README，确认本地与远程Tag相同；新增分支/Tag另行审核。

### 5. 防止成果覆盖

不在有未提交实验改动的当前目录直接merge/pull；不reset、不rebase、不force、不重新init。先保存未提交和忽略数据，再在独立集成分支（必要时另开工作树）处理README合并。远程README和本地实验提交通过双亲合并共同保留，不用任意一方覆盖另一方。

## 执行门槛

本报告不是发布许可。下一步需要确认：公开历史隐私范围、未提交实验成果的保存安排，以及上述接入/合并/正常推送方案。技术检查通过不等于Public内容审核通过。本次停在此处，等待确认后才执行实际接入。
