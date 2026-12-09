# MA-PROF-01 历史证据索引与边界

本索引把不同测量边界分开。任何两行都不得相加形成“完整耗时构成”。所有结论限于原固定 Commit、设备与样本。

| 证据 | 固定 Commit / 报告 | 可用事实 | 不能回答的问题 |
|---|---|---|---|
| Phase C 在线四层 | `22eb7fa54adaf92f9362c268407f255615e5b3ad` 的性能报告；当前基线保留 `v3_practical_u50/MVP05_PHASE_C_ONLINE_PERFORMANCE_REPORT.md` | Mate 80 四 Case 合并 C0=4178.053 ms、C2=3693.663 ms，降低 11.594%；是串行四层，不是 E2E | 当前 R0 内 Self／Prepare／Cross／FFN 的各自耗时 |
| Phase D B2 在线 | `857f330d357904c57cf3583038458d156295e51d`；`phase_d_mvp03_b_online/MVP03_B_ONLINE_PERFORMANCE_REPORT.md` | B0 F7–F17：BuildMemory 463.346、MA 模块 5118.663、ModelPredict 7695.435、帧 Wall 12317.494 ms。B2 的 Build 收益三轮均正，但 ModelPredict／E2E 净收益不可辨识 | MA 图内各算子；不能把 Build、MA、Predict、Wall 相加 |
| KVR-01 | `123bd8b10d121303ab0394c3cf5d0c85f3b9eb97` | 五种条件 K/V 复用策略的真实 Replay、正确性、缓存容量与跨帧摊销 | R1/R4 的缓存收益不能替代无跨帧缓存 R0 的细粒度基线 |
| KVR-01.1 | `019639c7a761c401744405da93b1cbc85a312905` | 六视频统一 PC R0–R4；R1 六视频等权平均 +1.963%，但不同视频有正有负。已有 Prepare 与 Cross 外层计时 | 共同 Self、Selector 子项、Cross QK／Softmax／PV 和 FFN 未完整分离 |
| CAT-01 | `50efd174c3824ca6cb337c9212e39fa95842d2ae`；`cat01/CAT01_REPORT.md` | 12 个真实 Case 的 post-projection 单层完整 Attention；Q/KV/H 分组 Case 平均速度分别 0.781×/0.531×/0.545×，全部慢于 Dense | 不含 Selector、Projection/RoPE、SMR 反馈和完整四层 MA；不能据此否定所有后端分组 |
| CAT-TIR-01 | `50efd174c3824ca6cb337c9212e39fa95842d2ae` 所属 CAT 证据 | 增量 Packing 局部约省 0.93 ms／帧，完整四层 Replay 约 600–700 ms／帧，未建立净加速 | 不能据此宣称 Pack 已消除或全局收益成立 |
| CAT-02A-R | `b2665580e7fbaf2daa53004fd75cf44d54e7be26`；`cat02ar/CAT02AR_RESEARCH_REPORT.md` | GPU resident post-projection 单层 Dense 总 Wall 中位约 3.892–4.761 ms；flat 约 5.554–7.223 ms；真实六例数值诊断通过 | 不含选择、投影、SMR 和完整 MA；物理 cache／DRAM／occupancy UNKNOWN；不能当完整在线 GPU 延迟 |
| 旧 V3 Profiling | `v3_selector/reports/V3D_PROFILING_REPORT.md` | 记录质量门触发后 NOT EXECUTED；其他旧 Profiling 使用 D3／旧 Selector | 不代表当前 U50-S64-P1，不能用于本轮主排名 |

## 历史证据导出的缺口

1. PC R0 的真实四层执行图尚缺统一、非嵌套的 Self／Prepare／Cross／FFN 外层边界，以及内部 QK、Softmax、PV、Projection、SMR 边际成本。
2. Mate 80 历史结果只足以定位到 BuildMemory／MA 模块／E2E 的关系；没有同协议原生逐算子 Trace，不能把 PC 百分比移植到手机。
3. GPU 强 Dense 只覆盖投影后单层；与 PC 完整四层的绝对毫秒不可直接比较。
4. Pack 的既有收益上限明显小于整个四层模块，但当前 Cross 大 Score、Self 和 Prepare 谁占主导，必须由新实测决定。

本轮因此只补第 1 项，保留第 2、3 项为明确 MISSING，不连接手机或开发新 GPU Kernel。
