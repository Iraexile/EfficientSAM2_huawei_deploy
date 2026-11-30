# 数据来源与归档口径

归档来源为本地 `C:/Users/hp/EfficientSAM2` 下的 `pc/structured_memory`、`pc/structured_memory_v2`、`pc/p4`、`pc/edgescope_alignment` 及九份根目录相关文档。归档过程只复制文件，不编辑原始实验数据。

`FILE_INDEX.csv` 是原始路径到归档路径的权威映射；每行记录分类、字节数和源文件 SHA-256。`EXCLUDED_FILES.csv` 覆盖全部扫描但未上传的文件及原因。归档清单与说明文件属于本轮生成物，不冒充历史实验原始输出。

排除原则：大型 Tensor / Raw Output、模型与 ONNX、应用包与二进制、恢复压缩包、缓存与构建树、完整第三方源码、屏幕截图、完整设备 / 系统日志、超过 25 MiB 的文本文件，以及敏感信息预检命中的文件。关键修改版 SDPA 源码 / Shader 采用白名单保留。25 MiB 是本次保守上限，不表示 GitHub 的绝对限制；未使用 Git LFS。

`SHA256SUMS.txt` 用于检查归档副本在传输后是否一致，不为被排除的大型原始数据提供替代证据。历史文件内已有的哈希清单只覆盖其生成时存在的资产；后续补充文件不追溯宣称被旧清单覆盖。
