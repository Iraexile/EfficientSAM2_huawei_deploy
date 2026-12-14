#!/usr/bin/env python3
from pathlib import Path
import html, json, re, shutil

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
OUT=ROOT
src=(BASE/'report.public.work.html').read_text(encoding='utf-8')
src=src.replace('EfficientSAM2 · 本周科研汇报 · 2026-12-14','EfficientSAM2 · 科研机制与证据链 · 第二版')
slides=[]
SOURCES={
'map':'P1 f90cda71；RCR08 25c9d17c','cat':'CAT00 ef3b0755；CAT00V f1f5cd67；CAT01 7c21e3f4；CAT02AR b2665580',
'kvr':'KVR01.1 019639c7；CAT-TIR01 50efd174；MVP03B/04 固定成果','prof':'MA-PROF-01 45e582d4',
'cfa':'CFA01 固定报告；CFA02.1 4af867ab','k01':'K01 b1972e0c','q':'RCR01–08 固定成果；最终 25c9d17c'}

def esc(x): return html.escape(str(x),quote=True)
def slide(title,lead,body,section,nav,source,tag='SCHEMATIC / MEASURED',notes=''):
 i=len(slides)+1
 notes=notes or lead+' 本页按“操作位置—设计—证据—决策”展开，示意图不冒充实测。'
 slides.append(f'<section class="slide" id="slide-{i:02d}" data-section="{section}" data-nav="{esc(nav)}" data-source="{esc(source)}" data-notes="{esc(notes)}"><div class="section-head"><div><div class="eyebrow">{i:02d} · RESEARCH MECHANISM</div><h1>{title}</h1><p class="lead">{lead}</p></div><span class="tag accent">{tag}</span></div>{body}<div class="scope-line"><span>第二版：机制展开；只读固定成果，不重新运行科研实验</span><span>实线＝数据流；虚线＝控制/反馈；图示不代表注意力权重</span></div></section>')
def card(title,text,cls=''):
 return f'<div class="card {cls}"><h2>{title}</h2>{text}</div>'
def bullets(items): return '<ul class="evidence-list">'+''.join(f'<li>{x}</li>' for x in items)+'</ul>'
def grid(items,cols=2): return '<div class="grid cols-'+str(cols)+'">'+''.join(items)+'</div>'
def note(x): return f'<div class="note-box compact-note">{x}</div>'
def pipeline(labels,focus=()):
 parts=[]
 for i,x in enumerate(labels):
  if i:parts.append('<b>→</b>')
  parts.append(f'<div class="{"focus" if i in focus else ""}">{x}</div>')
 return '<div class="pipeline">'+''.join(parts)+'</div>'
def minimap(active):
 return '<div class="minimap">'+pipeline(['Encoder','四层 Memory Attention','Decoder','Memory Encoder','Bank / FIFO'],(1,) if active=='ma' else ())+'</div>'
def bars(labels,values,colors=None,fmt='{:.3f}',height=230):
 colors=colors or ['#E1FD09']*len(values); lo=min(0,min(values)); hi=max(values); span=hi-lo or 1
 w=700/len(values); zero=25+(hi/span)*(height-65)
 out=[f'<svg class="svgchart" viewBox="0 0 700 {height}" role="img">']
 for i,(lab,val) in enumerate(zip(labels,values)):
  x=25+i*w+10; bw=w-24; y=25+(hi-max(val,0))/span*(height-65); yy=25+(hi-min(val,0))/span*(height-65)
  h=max(2,yy-y); out += [f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="6" fill="{colors[i]}"/>',f'<text x="{x+bw/2:.1f}" y="{max(16,y-7):.1f}" text-anchor="middle" fill="#fff" font-size="14">{fmt.format(val)}</text>',f'<text x="{x+bw/2:.1f}" y="{height-8}" text-anchor="middle" fill="#aaa" font-size="12">{esc(lab)}</text>']
 out += [f'<line x1="20" y1="{zero:.1f}" x2="690" y2="{zero:.1f}" stroke="#666"/>','</svg>']
 return ''.join(out)
def flow_svg(mode):
 if mode=='q75':
  labels=['A 真算','B 真算','C 真算','D ← U_B']; arrows=[(1,3)]
 elif mode=='r1':
  labels=['A 真算','B ← (A+D)/2','C ← (A+D)/2','D 真算']; arrows=[(0,1),(3,1),(0,2),(3,2)]
 else:
  labels=['A 真算','B ← U_A','C ← U_A','D 真算']; arrows=[(0,1),(0,2)]
 pos=[(120,55),(400,55),(120,190),(400,190)]; out=['<svg class="mechanism" viewBox="0 0 640 280">']
 for a,b in arrows:
  x1,y1=pos[a];x2,y2=pos[b];out.append(f'<path d="M{x1+65} {y1+35} L{x2-65} {y2+35}" stroke="#E1FD09" stroke-width="3" marker-end="url(#arr_{mode}_{len(slides)})"/>')
 out.insert(1,f'<defs><marker id="arr_{mode}_{len(slides)}" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#E1FD09"/></marker></defs>')
 for i,((x,y),t) in enumerate(zip(pos,labels)):
  fill='#E1FD09' if '真算' in t else '#282828'; color='#111' if '真算' in t else '#ddd';out += [f'<rect x="{x-70}" y="{y}" width="180" height="72" rx="12" fill="{fill}" stroke="#666"/>',f'<text x="{x+20}" y="{y+43}" text-anchor="middle" fill="{color}" font-size="16">{t}</text>']
 return ''.join(out)+'</svg>'

def topology_svg():
 selected={(1,1),(2,1),(3,2),(3,3),(0,4),(1,5),(2,5)}
 out=['<svg class="mechanism" viewBox="0 0 640 330">']
 for y in range(7):
  for x in range(7):
   sel=(x,y) in selected;out.append(f'<rect x="{35+x*55}" y="{20+y*42}" width="48" height="35" rx="3" fill="{"#E1FD09" if sel else "#202020"}" stroke="#555"/>')
 out += ['<text x="450" y="70" fill="#fff" font-size="19">4 连通：2 个分量</text>','<text x="450" y="105" fill="#aaa" font-size="15">对角不相连</text>','<text x="450" y="175" fill="#E1FD09" font-size="19">8 连通：1 个分量</text>','<text x="450" y="210" fill="#aaa" font-size="15">对角允许相连</text>','<text x="35" y="325" fill="#aaa" font-size="13">每格＝一个 4×4 Token Block；颜色＝是否被选中</text></svg>']
 return ''.join(out)

# 1–4 overview
slide('第二版：把研究“怎么做、为什么转”讲清楚','36 页机制图、原始证据与六视频逐帧交互；第一版独立保留。',grid([card('最终实测','<div class="kpi-value acid">17.910%</div><p class="small">E→R 完整 MA；4/4 轮正向</p>'),card('质量边界','<div class="kpi-value quality">−0.060 pp</div><p class="small">六视频 R−S J&F；困难帧保留</p>'),card('研究转折','<div class="kpi-value small-kpi">切碎 → 缩形</div><p class="small">保留成熟 Dense，减少真实 Q 行</p>')],3)+note('本版扩展 CAT、KVR、TIR、CFA、K01、Query 减量与二维恢复；负面结果不隐藏。'),0,'总览',SOURCES['q'],'MEASURED / EVALUATED')
slide('全模型地图：所有修改都发生在四层 MA','当前帧经 Encoder、四层 MA、Decoder 与 Memory Encoder，再进入下一帧 Bank/FIFO。',pipeline(['Image Encoder','Memory Attention ×4','Mask Decoder','Memory Encoder','Bank / FIFO'],(1,))+grid([card('条件帧 F0','保持 4096 Token；经 K/V Projection 与 RoPE，SCMA 选择 Top-128 个 4×4 Block＝2048 条件 Key。'),card('动态尾部','F7 为 5144：非条件历史、recent=4096 与 pointer 等；不是把当前帧混成一个缓存。')])+note('F7：E 的 Cross Key=9240；S/Q/R=7192。正式 Cross Query 永远 4096。S64 仅用于条件选择评分。'),0,'总览',SOURCES['map'])
slide('单层 MA 地图：真实串行，残差语义不变','每层 Self → residual → Cross → residual/FFN → 下一层；后续研究只替换指定子路径。',pipeline(['当前状态','Norm / Self','＋ residual','Cross','＋ residual / FFN','下一层'],(1,3))+grid([card('CAT / KVR / TIR','作用于条件 K/V 选择、复用和 Pack；不改变 S64 坐标或正式 Cross 4096 Q。'),card('Q75 / Q50-R1','只缩 Self Q；完整输入 QKV Projection 与 RoPE，K/V=4096，Output Projection 只一次，恢复原 residual。')])+note('最终 R＝P1+B2+Q50-R1；不实装 CAT 分组、KVR、TIR、CFA 或 K01 候选。'),0,'总览',SOURCES['map'])
slide('研究路径：负结果推动三次转向','不是任务列表，而是“空间结构—系统复用—主成本—规则缩形”的因果链。','<div class="chain">'+''.join(f'<div class="chain-item"><span>{a}</span><h3>{b}</h3><p>{c}</p></div>' for a,b,c in [('CAT','空间分区能否赢？','几何规律存在；12/12 更慢'),('KVR / TIR','跨帧复用能否赢？','局部收益；完整收益有限'),('PROFILE','成本在哪里？','QK+PV 是主成本'),('CFA / K01','稀疏与 Kernel 能否赢？','均慢于 Dense'),('RCR','规则缩形能否赢？','R1 恢复后形成真机净收益')])+'</div>'+note('观察、推断与决策分开：机制解释不等同于已证明的硬件根因。'),0,'总览',SOURCES['q'])
# CAT 5-11
slide('CAT-00：从 4096 Token 到 Block 邻接','64×64 Token 网格 → 16×16 Block 网格；每层选择 128 个 Block。',topology_svg()+note('分量数衡量几何邻接；最大分量占比＝最大连通分量 Block 数/128；孤立点＝无 4 邻接邻居。Jaccard=|A∩B|/|A∪B|。'),1,'CAT',SOURCES['cat'])
slide('CAT-00：Row-run、包围框与时间复用不是一回事','行连续段影响 Packing；时间/层间重合决定能否继承，不保证物理连续。',grid([card('Row-run','逐行扫描连续选中段。同一连通分量仍可产生多个 Row-run；平均 41.16。'),card('包围框 / 填充率','覆盖矩形范围与真实选择占比；小包围框不代表所有位置有效。'),card('时间 Jaccard','同一对象相邻帧的同层集合：0.878；可支持复用假设。'),card('层间 Jaccard','同一帧相邻层集合：0.612；不能直接跨层共享一次选择。')],4)+note('时间 Jaccard 使用“前一同层事件”的定义；层间指标独立计算。'),1,'CAT',SOURCES['cat'])
slide('CAT-00：真实分布显示“平均紧凑，长尾破碎”','Val30 / 61 对象 / 14,228 选择事件；不是只看均值。',grid([card('真实事件分布','<img id="catDistribution" class="media-img" alt="CAT 真实拓扑分布">'),card('总体与反例',bars(['分量4','分量8'],[8.49,6.19],fmt='{:.2f}')+'<p class="small">最大分量占比 0.794；soapbox F23 O2 L0 为 16 分量，最大占比仅 0.203。</p>')])+note('分布图直接由 topology_events.csv 汇总；不是从均值合成。'),1,'CAT',SOURCES['cat'],'EVALUATED')
slide('CAT00V：逐事件浏览真实选择形状','切换真实紧凑/破碎案例与 4/8 连通解释；只显示 Block ID，不解释为注意力强度。','<div class="media-layout"><div class="card"><img id="catCaseImage" class="media-img keyframes" alt="真实 CAT Block ID 拓扑"></div><div class="card"><h2>拓扑浏览</h2><select id="catCaseSelect"><option value="compact">紧凑：soapbox F92 O1 L0</option><option value="fragmented">破碎：soapbox F23 O2 L0</option><option value="temporal">时间变化案例</option><option value="rowrun">Row-run 案例</option></select><button id="catConnectivity" class="video-button small-button">切换：当前 4 连通</button><div id="catCaseStats" class="note-box"></div><p class="small">点击图像可放大；真值颜色固定。图形来自实际选择 ID。</p></div></div>',1,'CAT',SOURCES['cat'],'MEASURED / INTERACTIVE')
slide('CAT-01：72 个正确性捕获 ≠ 12 个性能 Case','六视频 × 三帧 × 四层＝72；先逐 ID 对拍，再在 12 个真实 Case 上公平计时。',grid([card('捕获与对拍',bullets(['72/72 selected IDs 一致。','SMR、原始 ID 顺序与数值门保持。','P1 同源资产，禁止跨源拼加速比。'])),card('性能设计',bullets(['4096×7228；QK+PV 30.316 GFLOPs。','D/Q/KV/H 四组，各组总线程预算 4。','D＝MKL4；候选＝4 tasks × MKL1。','12 Case 独立报告，不用单例代替分布。']))])+note('“捕获”用于正确性，“Case”用于性能；二者数量与目的不能混用。'),1,'CAT',SOURCES['cat'])
slide('CAT-01：分区后仍须全局 Softmax 归并','每个分区保存局部 m、分母 l 与加权和 z；数值可等价，执行成本却增加。','<div class="formula">p(q)=softmax(qKᵀ/√256)；分区 i 保存 mᵢ、lᵢ、zᵢ<br>m=max(mᵢ)，l=Σlᵢexp(mᵢ−m)，z=Σzᵢexp(mᵢ−m)，输出=z/l</div>'+pipeline(['Q tile','D / Q / KV / H 分区','局部 online softmax','稳定归并','完整输出'],(2,3))+grid([card('D / Q','按通道或 Query 划分；归并与调度模式不同。'),card('KV / H','按 Key/Value 或 Head 划分；H 条件内最长任务约 1.02×，但完整总路径仍慢。')])+note('此页是算法结构图；等价性与性能分别由数值门和真实计时支持。'),1,'CAT',SOURCES['cat'])
slide('CAT-01：12/12 更慢，Token-major 不是连续 Block','一个 4×4 Block 在 Token-major 中是四个短连续段；Block-major/Pack 才形成连续物理布局。',grid([card('真实性能',bars(['Q','KV','H'],[.781,.531,.545],['#FF8A75']*3,fmt='{:.3f}×')+'<p class="small">Q 137.94→176.89 ms；KV 145.92→274.64 ms；H 138.12→253.63 ms。</p>'),card('机制解释',pipeline(['Token-major','4 个短段 / Block','Gather / Pack','多调用＋归并','净退化'])+bullets(['逻辑相连不自动变成 DRAM 连续。','Pack、线程切换与归并成本必须计入。','不把这些解释写成已直接测得的硬件根因。']))]),1,'CAT',SOURCES['cat'],'MEASURED')
slide('CAT02A/AR：减少规划成本，仍无法扭转完整路径','从连通分区到 Row-run、直接索引与 Packing，再修复规划；结论按已核验成果表述。',grid([card('规划修复','<div class="kpi-value small-kpi">18.42 → 1.30 ms</div><p class="small">flat planning 约 0.043 ms。</p>'),card('完整性能','<div class="kpi-value small-kpi bad">六例仍无净优势</div><p class="small">剩余 Gather、Pack、调用与归并不能忽略。</p>')])+note('旧 CAT02A 指定 Commit 未核验，标 UNVERIFIED；不反推旧实测。停止“连通性必然带来性能”的研究假设。'),1,'CAT',SOURCES['cat'],'MEASURED / UNVERIFIED LEGACY')
# KVR
slide('KVR：缓存的是完整 Projection 后向量，不是选中后的 K','条件 Bank 跨帧稳定，R1 复用完整 Post-RoPE K；动态 history/recent/pointer 不走此路径。',grid([card('R0 / R1',pipeline(['条件 4096 Token','K Projection＋RoPE','R1 缓存完整 K','每层选择 / Gather','Cross'],(2,))+'<p class="small">R1：16 MiB；V 仍按选择处理。</p>'),card('R2 / R3 / R4',bullets(['R2：缓存完整 V 16 MiB；K 重算。','R3：完整 K+V 32 MiB。','R4：完整 K＋lazy V valid bits，32.015625 MiB。','所有候选仍须处理当前动态 Query 与输出。']))])+note('KVR-R1 与最终 Q50-R1 是不同任务重名；RCR08 未启用 KVR。'),2,'复用与增量',SOURCES['kvr'])
slide('KVR-01.1：六视频收益小且跨视频波动','命中率不是性能；访问成本、缓存准备和剩余路径决定净收益。',grid([card('平均 MA 改善',bars(['R1','R2','R3','R4'],[1.963,.281,1.722,1.593],fmt='{:.3f}%')+'<p class="small">正轮数：15/18、8/18、13/18、12/18。</p>'),card('跨视频反例',bullets(['bike-packing：命中率最高 98.203%，R4 −4.554%。','drift-straight：命中率最低 96.191%，R4 +8.819%。','R4 总范围 −4.554%…+8.819%。','KVR00 16/16 容差通过；历史移动端 Position-ID 接口失败保留。']))]),2,'复用与增量',SOURCES['kvr'],'MEASURED / EVALUATED')
slide('CAT-TIR：固定槽位让“只更新变化 Block”可实现','bitset XOR 求新增/移除；交集保持原位，变化超过阈值或版本失效则全量重建。',pipeline(['上一版本 IDs','bitset XOR','交集保持','移除释放＋新增插入','固定槽位 K/V Pack'],(1,2,3))+grid([card('逻辑写入','<div class="kpi-value small-kpi">1056 → 164.28 MiB</div><p class="small">−84.44%；不是 DRAM 实测。</p>'),card('真实系统',bullets(['局部 Pack 约 0.93 ms/帧。','完整 Replay 无可靠净收益，bootstrap 跨零。','T1/T2 额外固定 buffer 56.47 MiB；T23 28.23 MiB。','阈值 32；T23＝L0/L1 T0，L2/L3 T2。']))]),2,'复用与增量',SOURCES['kvr'],'DERIVED / MEASURED')
slide('B2：只省去重复 SMR ID 索引构造','Direct SMR IDs 不免除 Feature Gather、Position、校验与输出搬运；最终保留 Host 小改。',pipeline(['SMR IDs','B0：find / 反向构造','B2：直接复用 IDs','四层 Feature Gather','Position＋Cross'],(2,))+grid([card('历史局部结果',bullets(['BuildMemory −40.522%。','MA −3.626%。','E2E 区间跨零，不能宣称全模型同等加速。'])),card('最终采用边界','只将 B2 纳入 S/Q/R 共同路径；KVR/TIR 均不进入 RCR08，因此收益不可叠加。')]),2,'复用与增量',SOURCES['kvr'])
# prof CFA K
slide('Profiling：优化方向由主成本而不是直觉决定','PC CPU FP32 四线程四层 Replay；插桩与未插桩边界分开。',grid([card('模块占比',bars(['Self','Cross','FFN','Prepare'],[31,46,13,9],['#8A8A8A','#E1FD09','#8A8A8A','#8A8A8A'],fmt='{:.0f}%')),card('收益上限', '<div class="kpi-value small-kpi">≈429 ms</div>'+bullets(['QK+PV 约占未插桩 R0 63.8%。','S64 约 6–7 ms。','K/V Pack 约 4.2–5.1 ms。','下一步应动真实矩阵，而非只优化 Selector。']))]),3,'瓶颈与Dense',SOURCES['prof'],'MEASURED')
slide('CFA-01：Query 相似，不代表 Attention 支持相同','Q 行对完整 Key 的支持由 Softmax 质量定义；比较 Q、Top-K 和共同质量三种量。','<div class="formula">p_q(k)=softmax(qKᵀ/√256)</div>'+grid([card('95% 支持中位 Block 数',bars(['L0','L1','L2','L3'],[198,189,43,67],fmt='{:.0f}')),card('直接反例', '<img id="cfaCounterexample" class="media-img short-img" alt="CFA 支持反例"><p class="small">goat F08 L1 Q758/759：cosine .958；Top64 Jaccard .580；common mass 约 .405。</p>')])+note('48 个 video×layer×granularity 组合均未过预登记门；没有在线近似或 Mask 质量实验。'),3,'瓶颈与Dense',SOURCES['cfa'],'EVALUATED')
slide('CFA-02：按依赖分组后，Gather/Scatter 与多 SDPA 变贵','固定分组与依赖自适应分组；先修复重复 Output Projection，再恢复正式实验。',pipeline(['完整 Q','Gather / 分组','多个 SDPA','Scatter','一次 Output Projection'],(1,2,3))+grid([card('正确性回归','72/72 数值检查 PASS；初始重复投影实现错误保留，修复说明独立归档。'),card('正式结果','216/216 配对更慢；示例四层 MA 780.269→1118.988 ms。216/360 等不同统计口径不混用。')]),3,'瓶颈与Dense',SOURCES['cfa'],'MEASURED')
slide('K-01：成熟 Dense 的 online softmax 已是强基线','Q tile 外层、KV tile 内层；m/l/z 在线更新，避免把“自写”误当优化。','<div class="formula">m′=max(m,rowmax(S))；l′=l·exp(m−m′)+rowsum(exp(S−m′))<br>z′=z·exp(m−m′)+exp(S−m′)V；最终 output=z/l</div>'+pipeline(['Q tile','KV tile 1','KV tile 2','…','m/l/z 输出'],(4,))+note('该图解释成熟 Dense 计算组织；不是声称已逐指令分析供应商 Kernel。'),3,'瓶颈与Dense',SOURCES['k01'])
slide('K-01：三种 Host 组织均未赢过成熟实现','Query-major、KV-major、Hierarchical 只是研究代理；不是 Mate 80 Kernel 结果。',grid([card('CPU Host orchestration proxy',bars(['Custom','Dense'],[64.289,40.997],['#FF8A75','#E1FD09'],fmt='{:.3f} ms')+'<p class="small">+57.170%。</p>'),card('GPU Triton',bars(['Custom','Dense'],[6.009,2.345],['#FF8A75','#E1FD09'],fmt='{:.3f} ms')+'<p class="small">+156.339%；不可外推手机。</p>')]),3,'瓶颈与Dense',SOURCES['k01'],'MEASURED')
slide('关键转折：不再切碎大矩阵，改为规则矩形真实缩形','保持 Dense 调用结构，减少 Self Q 行；其余 K/V、Cross 与残差按原语义执行。',grid([card('放弃：不规则分组',pipeline(['4096 Q','Gather / 多分组','多 Kernel','Scatter / 归并','Host 开销'])+'<p class="bad">CFA / CAT / K01 均未获得完整净收益。</p>'),card('采用：规则缩形',pipeline(['4096 输入','规则选 2048/3072 Q','一次矩形 Dense','投影后恢复','原 residual'],(2,))+'<p class="acid">RCR08：最终 MA 与 E2E 同轮净收益。</p>')]),3,'瓶颈与Dense',SOURCES['q'])
# RCR
slide('RCR-01：为什么选择 Self Q，而不是继续压 Cross','Self 与 Cross 成本分开归因；Q 行可规则减少，K/V 与 Cross 的因果语义保持。',grid([card('操作位置',minimap('ma')+bullets(['仅四层 Self Attention Q。','输入 QKV Projection 全量。','RoPE 坐标来自原位置。','Cross 4096 Q 不变。'])),card('判定顺序',bullets(['先看投影后更新误差。','再看独立因果 J/J&F。','最后测完整 MA 与 E2E。','不用 FLOPs 下降代替真机收益。']))]),4,'规则Query减量',SOURCES['q'])
slide('Q50 / Q75：代表真实计算，缺失行恢复投影后更新','2×2 网格；U 是 Self 输出经一次 Output Projection 后的更新，不是 Q/K/V 或 Attention 权重。',grid([card('Q50：保留 A / D',flow_svg('q50')),card('Q75：保留 A / B / C',flow_svg('q75'))])+note('Q50：B/C 原方案复制 U_A；Q75：D 复制 U_B。恢复 4096 后逐位置加各自 residual。'),4,'规则Query减量',SOURCES['q'])
slide('Q75：质量筛选通过，但 PC 稳定门与 E2E 不确定性保留','先证明 Q75 可用，再以 Q50 质量反例驱动二维恢复；不虚构研究时间顺序。',grid([card('soapbox J&F',bars(['P1','原Q50','Q75'],[93.393174,91.536163,92.963],['#8A8A8A','#FF8A75','#E1FD09'],fmt='{:.3f}')),card('跨阶段证据',bullets(['原 Q50 −1.857011 pp，FAIL；Q75 −0.430174 pp。','RCR03 六视频 −0.109 pp；8/9 正轮，严格稳定门 FAIL。','RCR04 Mate80 MA −5.28%；E2E 1.93% 区间跨零。','困难视频绝对质量不被平均值掩盖。']))]),4,'规则Query减量',SOURCES['q'],'EVALUATED / MEASURED')
slide('RCR05：一维 F/D/I 用不同锚点修复同一问题','都保留 2048 代表；D 依实际 Post-RoPE Q 距离切分，I 在相同固定锚点间线性插值。',grid([card('F：固定','每行长度 6 组；锚点 0/2/5，其余复制最近代表。'),card('D：依赖切分','长度 12 macroblock；在 5/6/7 后按真实 Q 距离选择切点。'),card('I：插值','使用 F 的锚点；行内按位置线性插值。')],3)+note('局部平均更新误差 F/D/I＝1.6276/1.5809/1.1942%；288 seams，最大-TV seam hit 73/96。代理指标不是质量。'),4,'规则Query减量',SOURCES['q'])
slide('RCR05：局部误差改善，完整视频质量仍失败','三方案都未优于旧 Q50；按停止规则不进入性能实验。',grid([card('soapbox J&F 损失',bars(['F','D','I'],[-3.603,-2.172,-1.899],['#FF8A75']*3,fmt='{:.3f} pp')),card('决策',bullets(['I 改善局部均值，却仍 −1.899 pp。','Q 距离与切缝 TV 不能代表 U 或 Mask。','性能 NOT_RUN；不是“0%”或“性能失败”。','转向利用 2×2 的双向二维结构。']))]),4,'规则Query减量',SOURCES['q'],'EVALUATED / NOT_RUN')
slide('RCR06：R0 / R1 / R2 恢复的是 U，不是 Query','A=(0,0)、D=(1,1) 是主对角代表；R1 共享两点均值，不是 bilinear。',grid([card('R0：复制 A',flow_svg('q50')),card('R1：A/D 均值',flow_svg('r1'))])+note('R2：B/C 使用真实上、下、左、右邻居，边缘按实际 2/3/4 个邻居求均值；A/D 保持不变。最终 X_i+Û_i。'),5,'二维恢复',SOURCES['q'])
slide('RCR06：二维代数与真实空间反例必须同时看','R2 内部误差=Laplacian/4 是代数恒等式；真实诊断仍有点级与最大值恶化。',grid([card('真实诊断',bullets(['2 F7 × 4 层 × 2048 缺失 × 3＝49,152 行。','R1/R2 Mean/P99 改善 8/8。','R1 有 28.32%–34.03% 点比 R0 更差。','soapbox L2 R1 最大 42.439%＞R0 40.617%。'])),card('质量与初步性能',bullets(['soapbox / drift R1 相对 P1：−0.605790 / −0.078228 pp。','R1 对 Q75 两固定 PC 完整 MA+SMR：6.44462% / 6.62039%。','不用均值改善推断每个位置都改善。']))]),5,'二维恢复',SOURCES['q'],'EVALUATED / MEASURED')
slide('RCR07：R1 以覆盖、简单性和净收益胜出','不是宣称 R2 普遍更差；R2 只验证两视频且没有一致性能优势。',grid([card('质量覆盖',bullets(['R1 六视频 J&F 84.826927；相对 P1 −0.045846 pp。','R2 仅两视频，平均较 R1 +0.137 pp。','选择基于完整覆盖与一致性，而非只挑最好均值。'])),card('成本与波动',bullets(['R1 约 .524M FLOPs/层；R2 约 4.194M。','逻辑 1 vs 8 MiB，不是 DRAM。','soapbox R2 +.871% 不确定；drift 2.072% 更慢。','R2 无一致性能优势。']))]),5,'二维恢复',SOURCES['q'],'EVALUATED / DERIVED')
slide('最终 R：SCMA+B2+Q50-R1 完整操作图','每一层只缩 Self Q；选择、Gather、Cross、FFN、残差与下一层输入均为真实串行。',pipeline(['原 4096 状态','全量 QKV＋RoPE','2048 Self Q / 4096 KV','Dense QK＋PV','一次 Output Projection','R1 恢复＋残差'],(2,3,5))+pipeline(['P1+B2 条件选择','4096 Cross Q / 7192 Key','Cross＋residual','FFN','下一层'],(1,))+note('F7 理论 Self QK+PV：E/S 68.719、Q 51.540、R 34.360 GFLOPs；理论减少不等同于实测。'),5,'二维恢复',SOURCES['q'])
slide('RCR-08：四臂把每一步收益与质量分开归因','E＝研究 E0＋共同 Host；S＝P1+B2；Q＝S+Q75；R＝S+Q50-R1。','<table class="table big-table"><thead><tr><th>臂</th><th>Self Q</th><th>Self K/V</th><th>Cross Q</th><th>Cross Key F7</th><th>Self GFLOPs</th></tr></thead><tbody><tr><td>E</td><td>4096</td><td>4096</td><td>4096</td><td>9240</td><td>68.719</td></tr><tr><td>S</td><td>4096</td><td>4096</td><td>4096</td><td>7192</td><td>68.719</td></tr><tr><td>Q</td><td>3072</td><td>4096</td><td>4096</td><td>7192</td><td>51.540</td></tr><tr class="highlight"><td>R</td><td>2048</td><td>4096</td><td>4096</td><td>7192</td><td>34.360</td></tr></tbody></table>'+note('Mate80 MindSpore Lite FP32 4 线程；F7–F17；独立完整视频运行、重置因果状态。MA / Predict / E2E 是不同或嵌套边界，不相加。'),6,'最终真机',SOURCES['q'],'DERIVED / PROTOCOL')
slide('RCR-08：最终真机性能正向，但仍约 10 秒/帧','每帧描述均值与同轮配对分列；n=4 仅探索性。',grid([card('MA / E2E 均值',bars(['E','S','Q','R'],[4616.230,4250.456,3980.358,3788.670],['#8A8A8A','#aaa','#C4CC63','#E1FD09'],fmt='{:.0f} ms')+'<p class="small">E2E：10822.055 / 10465.973 / 10192.823 / 10024.050 ms。</p>'),card('同轮配对',bars(['E→S','S→Q','Q→R','S→R','E→R'],[7.892554,6.349336,4.811497,10.863598,17.909509],fmt='{:.2f}%')+'<p class="small">E→R E2E 7.365959%；Q→R E2E 1.655272%。</p>')])+note('Q→R 四轮 4.302455 / 2.482794 / 5.636959 / 6.823779%；HWM R 5,579,580 KiB＞Q 5,499,812 KiB。'),6,'最终真机',SOURCES['q'],'MEASURED')
slide('RCR-08：平均质量、最差帧与覆盖范围一起报告','六视频对象 1，不是 DAVIS 全量；相对保持不等于所有视频质量高。',grid([card('质量汇总',bullets(['S/Q/R J&F＝84.815878 / 84.682804 / 84.755722。','R−S −0.060156 pp；R−Q +0.072918 pp。','共同三视频 E/S/Q/R＝78.337725 / 78.415522 / 78.250471 / 78.171895。'])),card('必须展示的反例',bullets(['kite-surf R＝44.361152。','kite F49 R−S −6.319227 pp。','kite F45 R−Q −5.481560 pp。','质量评价排除首尾后逐视频等权。']))]),6,'最终真机',SOURCES['q'],'EVALUATED')
slide('六视频逐帧验证：图像、指标与视频相互对齐','选择视频与任意帧；六面板同帧对照、J/F/J&F 同步、缩放、独立播放与合集。','<div class="video-lab"><div class="card"><img id="frameImage" class="media-img frame-img" alt="六视频逐帧真实预测对照"></div><div class="card controls"><select id="videoSelect"></select><input id="frameSlider" type="range" min="0" max="59" value="7"><div class="frame-buttons"><button id="prevFrame">← 上一帧</button><b id="frameLabel">F007</b><button id="nextFrame">下一帧 →</button></div><div id="frameMetrics" class="note-box"></div><button id="playSequence" class="video-button small-button">播放当前视频</button><button id="playCombined" class="video-button small-button secondary">播放六视频合集</button><p class="small">面板：RGB｜GT｜E/S｜Q｜R。E 仅 dog/soapbox/kite-surf；其余明确 DEFERRED。10 fps 为离线播放速度，不是设备 FPS。</p></div></div>',6,'最终真机',SOURCES['q'],'MEASURED / INTERACTIVE')
slide('研究决策：保留 R，明确没有证明什么','当前证据支持一个研究候选，不支持实时或全量部署结论。',grid([card('已支持',bullets(['规则 Query 真实缩形优于不规则分组的系统路径。','R1 使 Q50 通过当前六视频探索质量筛选。','E→R MA 17.910%，E2E 7.366%。'])),card('未解决',bullets(['n=4；温度与 Lite 二进制 UNKNOWN。','六视频对象 1；不是 Val30 全对象。','HWM 未改善；其余模块仍占大头。','未做跨后端逐位一致承诺。'])),card('下一步问题',bullets(['预登记扩大质量覆盖。','定位 Encoder/Decoder/Host 剩余成本。','独立研究恢复融合与内存成本。','任何后续实验另行授权。']))],3)+note('证据索引、逐页讲述稿、原始标量与交互验收随第二版独立归档；历史 FAIL 不被覆盖。'),7,'结论与证据',SOURCES['q'],'RESEARCH DECISION')

assert len(slides)==36,len(slides)
main='<main id="slides">'+''.join(slides)+'</main>'
src=re.sub(r'<main id="slides">.*?</main>',main,src,flags=re.S)
extra='''<style>
.minimap .pipeline{margin:5px 0 14px}.minimap .pipeline>div{font-size:13px;padding:10px}.mechanism{width:100%;height:285px}.short-img{height:230px}.small-button{margin:12px 0;padding:13px;font-size:15px}.secondary{background:#333;color:#fff}.video-lab{display:grid;grid-template-columns:1fr 360px;gap:16px}.frame-img{height:505px}.controls select,#catCaseSelect{width:100%;padding:13px;background:#191919;color:#fff;border:1px solid #555;border-radius:10px;margin:12px 0}.controls input{width:100%;accent-color:#E1FD09}.frame-buttons{display:flex;align-items:center;justify-content:space-between;margin:15px 0}.frame-buttons button,.controls button{cursor:pointer}.frame-buttons button{background:#282828;color:#fff;border:1px solid #555;padding:10px;border-radius:9px}.media-img{cursor:zoom-in}.chain{grid-template-columns:repeat(5,1fr)}
</style>'''
src=src.replace('</head>',extra+'</head>')
(OUT/'report.public.work.html').write_text(src,encoding='utf-8')
(OUT/'report.private.work.html').write_text(src.replace('本页不含原视频、GT 或预测图像。','本页包含真实预测与逐帧交互。'),encoding='utf-8')
print(json.dumps({'slides':len(slides),'output':str(OUT)},ensure_ascii=False))
