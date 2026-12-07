# MVP-03-B 真机构建环境

## 固定输入与实现

- 冻结科研基线：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`
- Codex 最终离线验收：`c19fafc46291ee8488424f834c1ae8489809a918`
- 候选实现及局部补证：`ca614fdaa2c9021226a4035b523be492f36e93e3`
- 设备：Mate 80（型号 VYG-AL00），HarmonyOS／OpenHarmony API 26，`aarch64`
- 推理后端：MindSpore Lite CPU、FP32、4 线程
- HDC：3.2.0f；主机 Python：3.12.16
- 构建入口：`hvigorw.bat assembleHap --mode module -p product=default --no-daemon`

## 实际 native 编译参数

从 ARM64 `build.ninja` 回读，独立 target 的两个 C++ 编译单元均使用：

```text
-Dphase_d_mvp03_b_probe_EXPORTS
-fdata-sections -ffunction-sections -funwind-tables
-fstack-protector-strong -no-canonical-prefixes -fno-addrsig
-Wa,--noexecstack -Wformat -Werror=format-security
-D__MUSL__ -O0 -g -fno-limit-debug-info -fPIC
```

B0/B2 位于同一二进制、同一进程和同一编译配置中。`-O0` 是本轮沿用签名应用的实际配置，不将其外推为发布构建或其他优化级别下的收益。

## 实际产物身份

| 私有本地产物 | Bytes | SHA-256 |
|---|---:|---|
| `entry-default-signed.hap` | 138268360 | `12eb1e29e6236228b023c7ec570d273a36c4231aee831831e7db7f6f4393c7f0` |
| ARM64 `libphase_d_mvp03_b_probe.so` | 525544 | `99638fc92c96d487e1c989f90d27f279e3ae322cc72a7b71d7e3084c1fef4cee` |

HAP、SO、签名材料、模型和数据集均不上传。这里仅记录公开哈希以固定实际被测二进制。

## 主工作区保护

构建前仅临时加入 `Mvp03BAbility`、`pages/Mvp03B` 和独立 native target。构建完成后，`src/app_adapter.py --restore` 按备份 SHA-256 恢复它接触的已有应用文件，并删除新建入口；其他既有修改不参与本候选 Commit。
