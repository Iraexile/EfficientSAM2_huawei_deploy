# P4-A/B复现

在现有完整本地工程和SDK环境复现。不要重跑prepare_checkpoint1.py，它是一次性初始生成器；最终源码已有后续修复，以native/当前文件为准。构建entry独立p4_probe（仅ARM64），确认BUILD SUCCESSFUL才安装。原ncnn库仍链接gpu_fine_profile版本，另编译command_p4.cpp同ABI覆盖对象；ABI头和Vendor Shader不改。

启动server.py绑定127.0.0.1:8719；hdc rport tcp:8719 tcp:8719。set_jobs.py smoke后启动P4ProfileAbility，先核验两次正确性与6个Pipeline；通过后set_jobs.py full重新启动。任务结束前不得改jobs.json。新复现保存旧results/后使用新run。

最终分析：analyze_dispatch.py <full-run> <smoke-run/p4_memattn_k01>，然后report_checkpoint1.py、plot_checkpoint1.py、package_checkpoint1.py。原始参考路径由jobs与资产manifest锁定。构建SDK命令与失败日志在本目录；签名配置不收入恢复包。

本地恢复包只含P4代码、证据及结果，依赖本地原始模型/SDK/静态库，非全项目镜像。原始输入权重和库用SHA锁定，不因打包删除或修改。图表绘图库在plot_deps项目隔离目录；requirements/安装日志保存，未改系统Python。
