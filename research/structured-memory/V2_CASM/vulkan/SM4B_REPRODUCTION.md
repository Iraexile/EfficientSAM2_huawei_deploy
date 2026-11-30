# SM4-B 最终实验复现

仅隔离CASM；不启动其他模型/NPU目标，不push。手机需已连接授权、解锁并保持应用前台。SDK/签名使用本地配置，不复制到公开资料。

1. `lifecycle_run_registry.json`选择最终run；`app_backup/fair_correct_jobs.json`、`fair_followup_jobs.json`保存实际工作负载。旧版本目录只读。
2. 输入是`lifecycle_inputs/topk.bin`、`mtp.bin`，源资产SHA见`lifecycle_inputs/assets.json`。如需重新准备，`prepare_lifecycle.py`只生成输入和旧life shader，不覆盖原始SM3-C资产。**不要重新运行一次性源码迁移脚本**（refine/extend/finalize/fair_metadata等）；最终C++源文件已包含修改。
3. 最终shader为`fair_{compact,gather,position}.comp`、`fairbits_*`以及索引/编码用`extra_*`。用现有glslangValidator的`-V --target-env vulkan1.1 -S comp`编译，再`spirv-val --target-env vulkan1.1`校验。BlockDesc64B、SelectionDesc32B、Push32B，均固定uint32字段；offset见`abi.hpp`。
4. `entry/src/main/cpp/CMakeLists.txt`的独立casm_memory_probe目标有效使用`-O2`。现有DevEco环境运行`hvigorw.bat assembleHap --mode module -p product=default --no-daemon`，必须确认BUILD SUCCESSFUL再安装signed HAP。不要因安装旧HAP得到“成功启动”就标记新版本通过。
5. 本机启动`app_server.py`（127.0.0.1:8718），hdc反向映射`rport tcp:8718 tcp:8718`。`set_fair_jobs.py correct`生成16组任务，启动`CasmAbility`。
6. 等待SUITE_COMPLETE，再运行`verify_lifecycle_delivery.py --correct <目录> --out <新JSON>`。通过后才`set_fair_jobs.py followup`，重新启动同一Ability。不要在任务未完成时改变app_jobs.json，否则会破坏回传run匹配。
7. 完成后运行`verify_lifecycle_delivery.py --correct <目录> --profile <目录> --out final_verification.json`，再`summarize_sm4b_final.py`、`write_sm4b_reports.py`。脚本会拒绝不完整样本及非预期容量结果。
8. 新复现应使用新目录/任务名，先保存现有final_results和报告。registry是运行指针，不改变科研Git历史。

正式FP32：Top-K/MTP各B0/B1/B2，预热各3次，6排列×10次=60/配置。单算子12 workload/策略×180=2160。补充格式比较N=12/配置；不能冒充60次正式协议。容量为PC全页粒度穷举+GPU最小边界和前一页验证，非8192次全GPU扫描。

原始GPU向量完整归档范围：此前76 cases保留二进制；本轮生命周期向量在Native读回后逐位oracle检查，CSV/事件与输入可复建，不逐次保留全部大向量二进制。欲留完整新向量须另行增加存档选项，不把该工作描述为已完成。

`sm4b_final_local_recovery.zip`是本阶段恢复包，包含最终源码、Shader、输入载荷、结果和清单；恢复构建仍依赖现有完整本地科研工程、SDK及依赖，不是整个项目/SDK镜像。原76案例和旧失败运行在原目录保留。
