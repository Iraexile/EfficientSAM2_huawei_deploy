#!/usr/bin/env python3
from pathlib import Path
import html,re,json
R=Path(__file__).resolve().parent
base=(R/'report.public.work.html').read_text(encoding='utf-8')
S=[]
BLUE='#72A7FF';ORANGE='#FFAD66';PURPLE='#B99CFF';GREEN='#8FE388';RED='#FF8177';GRAY='#78818C';ACID='#E1FD09'
def e(x):return html.escape(str(x),quote=True)
def svg(body,h=500):return f'<svg class="main-svg" style="height:{min(h,470)}px" viewBox="0 0 1400 {h}" role="img">{body}</svg>'
def txt(x,y,t,size=20,color='#ddd',anchor='start',weight='400'):return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{e(t)}</text>'
def box(x,y,w,h,t,color=GRAY,fill='#202020',size=19):
 lines=t.split('\n');s=f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{color}" stroke-width="2"/>'
 for i,line in enumerate(lines):s+=txt(x+w/2,y+h/2+(i-(len(lines)-1)/2)*25+7,line,size,color,'middle','600')
 return s
def arrow(x1,y1,x2,y2,color=GRAY,dash=False):return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="3" {"stroke-dasharray=\"9 7\"" if dash else ""} marker-end="url(#arrow)"/>'
DEFS='<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#aaa"/></marker></defs>'
def loc(active):
 items=[('F0/动态Bank','bank'),('条件K/V','cond'),('Cross','cross'),('当前Self','self'),('FFN','ffn')];s=''
 for i,(lab,key) in enumerate(items):
  c=ACID if key==active else GRAY;s+=box(35+i*245,10,190,42,lab,c,'#181818',16)
  if i<4:s+=txt(230+i*245,38,'→',20,GRAY)
 return f'<div class="location-strip">{svg(s,65)}</div>'
def bars(labels,vals,w=650,h=410,colors=None,fmt='{:.2f}',horizontal=True):
 colors=colors or [ACID]*len(vals);mx=max(vals);out=''
 if horizontal:
  for i,(l,v) in enumerate(zip(labels,vals)):
   y=35+i*(h-45)/len(vals);bw=(w-220)*v/mx;out+=txt(10,y+25,l,18);out+=f'<rect x="150" y="{y}" width="{bw}" height="40" rx="5" fill="{colors[i]}"/>'+txt(160+bw,y+27,fmt.format(v),18,'#fff')
 else:
  for i,(l,v) in enumerate(zip(labels,vals)):
   bw=(w-60)/len(vals)-20;x=30+i*(w-60)/len(vals);bh=(h-100)*v/mx;y=h-45-bh;out+=f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="5" fill="{colors[i]}"/>'+txt(x+bw/2,y-10,fmt.format(v),17,'#fff','middle')+txt(x+bw/2,h-15,l,17,'#aaa','middle')
 return svg(out,h)
def matrix(x,y,w,h,rows,cols,label,color=BLUE,partitions=None):
 s=f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" fill-opacity=".15" stroke="{color}" stroke-width="2"/>'
 if partitions:
  for px,py,pw,ph,c in partitions:s+=f'<rect x="{x+px*w}" y="{y+py*h}" width="{pw*w}" height="{ph*h}" fill="{c}" fill-opacity=".45" stroke="#fff" stroke-width="1"/>'
 s+=txt(x+w/2,y-15,label,19,color,'middle','600')+txt(x+w/2,y+h+30,'Key →',17,'#aaa','middle')
 return s
def qgrid(x,y,mode):
 pos=[('A',0,0),('B',1,0),('C',0,1),('D',1,1)];keep={'q100':set('ABCD'),'q75':set('ABC'),'q50':set('AD')}[mode];s=''
 for lab,dx,dy in pos:
  yes=lab in keep;c=BLUE if yes else GRAY;s+=box(x+dx*115,y+dy*100,95,78,lab,c,c if yes else '#181818',28)
  if not yes:s+=txt(x+dx*115+47,y+dy*100+98,'复制更新',15,GREEN,'middle')
 return s
def neighbor_grid():
 selected={(0,0),(1,1),(2,2),(2,3),(4,1),(5,2),(6,2)}
 return '<div id="v3NeighborGrid" class="neighbor-grid">'+''.join(f'<i data-xy="{x},{y}" class="{"selected" if (x,y) in selected else ""}"></i>' for y in range(7) for x in range(7))+'</div>'
def slide(title,body,text,source,notes,section=0,nav='主线',tag='SCHEMATIC / MEASURED'):
 i=len(S)+1;body=body.replace('id="arrow"',f'id="arrow_{i}"').replace('url(#arrow)',f'url(#arrow_{i})');screen=''.join(f'<p class="screen-text">{e(x)}</p>' for x in text)
 S.append(f'<section class="slide" id="slide-{i:02d}" data-section="{section}" data-nav="{nav}" data-source="{e(source)}" data-notes="{e(notes)}"><div class="section-head"><div><div class="eyebrow">{i:02d}</div><h1>{e(title)}</h1></div><span class="tag accent">{tag}</span></div>{body}<div class="screen-copy">{screen}</div><div class="scope-line"><span>{e(source)}</span><span>只读固定证据 · 未重新运行科研实验</span></div></section>')
# P01
b=svg(DEFS+matrix(60,100,270,220,4096,4096,'Self 4096×4096')+matrix(370,155,270,165,2048,4096,'Self 2048×4096')+matrix(60,385,270,70,4096,9240,'Cross 4096×9240',ORANGE)+matrix(370,385,270,70,4096,7192,'Cross 4096×7192',ORANGE)+bars(['E','S','Q','R'],[4616.23,4250.46,3980.36,3788.67],650,430,colors=[GRAY,GRAY,GRAY,ACID]).split('>',1)[1].rsplit('</svg>',1)[0],520)
# move right bars using nested SVG for P01
b='<div class="split"><div>'+svg(DEFS+matrix(30,80,260,210,4096,4096,'Self 4096×4096')+matrix(335,115,260,160,2048,4096,'Self 2048×4096')+matrix(30,365,260,70,4096,9240,'Cross 4096×9240',ORANGE)+matrix(335,365,260,70,4096,7192,'Cross 4096×7192',ORANGE),480)+'</div><div>'+bars(['E','S','Q','R'],[4616.23,4250.46,3980.36,3788.67],650,430,colors=[GRAY,GRAY,GRAY,ACID],fmt='{:.2f} ms')+'</div></div><div class="figure-caption">E→R MA 降时 17.91%　｜　六视频 R−S J&F −0.060 pp　｜　原生 E2E −7.37%</div>'
slide('EfficientSAM2：从条件 Memory 压缩到空间代表性 Attention',b,['本周目标：在保持分割质量的前提下，进一步减少 Memory Attention 的实际执行时间。','最终候选：SCMA + Q50-R1。'],'RCR08 · Mate80 CPU FP32 四线程；dog 4轮性能；六视频对象1质量','先看左侧两张矩阵：Self 减少 Query 行，Cross 减少条件 Key 列。右侧四臂都来自同批 Mate 80 实验，R 的 MA 最短。质量差与 E2E 同时列出，因此这不是实时化成功，而是有质量边界的研究候选。',0,'总览')
# P02
s=DEFS
for i,(lab,c) in enumerate([('F0 条件\n4096',ORANGE),('F1…F5 历史\n5×204',PURPLE),('F6 recent\n4096',PURPLE),('F7 当前\n4096',BLUE)]):s+=box(60+i*290,85,240,100,lab,c)+ (arrow(300+i*290,135,350+i*290,135) if i<3 else '')
s+=box(1140,85,190,100,'pointer\n28',PURPLE)+box(60,270,240,80,'4096',ORANGE)+box(300,270,240,80,'1020',PURPLE)+box(540,270,240,80,'4096',PURPLE)+box(780,270,130,80,'28',PURPLE)+txt(960,320,'= 9240',28,'#fff')+box(220,405,500,65,'SCMA：仅橙段 4096 → 2048；合计 7192',ACID)+txt(60,230,'Bank 拼接',20)+arrow(1200,200,1200,390,PURPLE,True)+txt(1050,430,'Mask → Memory Encoder → 下一帧 Bank',18,PURPLE)
slide('视频分割不是逐帧独立执行，而是依赖历史记忆',loc('bank')+svg(s),['条件帧提供初始目标信息；当前帧向条件记忆、历史记忆和最近帧查询。','我们只改变指定 Attention 路径，不改变首帧提示与后续真实因果反馈。'],'RCR08理论shape、CFA00 · 真实F7例，非固定全视频尾长','沿时间轴先区分条件、历史、recent 和当前帧。下方条带说明 9240 的真实组成，SCMA 只压缩橙色条件段。F0–F6 不干预，F7 开始；Mask 仍经 Memory Encoder 反馈到下一帧。',0,'总览')
# P03
s=DEFS+box(40,90,150,75,'Image\nEncoder')+arrow(190,128,250,128)
for i in range(4):s+=box(250+i*130,90,110,75,f'L{i}',BLUE)
s+=arrow(770,128,825,128)+box(825,90,150,75,'Mask\nDecoder')+arrow(975,128,1030,128)+box(1030,90,180,75,'Memory\nEncoder')
s+=box(200,240,190,80,'X 4096×256\nNorm＋QKV/RoPE',BLUE)+arrow(390,280,465,280)+box(465,240,190,80,'Self QK/PV\n4096×4096',BLUE)+arrow(655,280,730,280)+box(730,240,160,80,'OutProj\n＋residual',GRAY)+box(950,220,250,60,'Bank K/V＋S64选择/Gather',ORANGE)+arrow(1090,280,1090,340,ORANGE)+box(730,340,160,80,'Cross\n4096×7192',ORANGE)+arrow(890,380,950,380)+box(950,340,180,80,'OutProj＋残差\nFFN＋残差',GRAY)+txt(45,465,'CAT/KVR/TIR：条件 K/V',18,ORANGE)+txt(430,465,'CFA/K01/RCR：当前 Self',18,BLUE)
slide('在四层 Memory Attention 内区分 Self 与 Cross',loc('self')+svg(s),['Self 处理当前帧内部关系；Cross 让当前帧读取历史记忆。','SCMA 操作 Cross 的条件 K/V；后续 Q75/Q50 操作 Self 的 Query。'],'P1 / CFA00 / RCR08 · Self K/V来自当前状态，Cross K/V来自Bank','先沿蓝色 X 读 Self：当前状态自己产生 Q/K/V。再沿橙紫 Bank 读 Cross，Q 仍来自当前帧，K/V 来自记忆。四层串行输出到 Decoder 与 Memory Encoder，右侧标出不同研究的实际操作点。',0,'总览')
# P04
s=DEFS+box(30,110,280,150,'64×64 Token\n→16×16 Block\n每块4×4',ORANGE)+arrow(310,185,360,185)+box(360,110,280,150,'S64评分\n每8×8固定1个\n全条件＋动态K',BLUE)+arrow(640,185,690,185)+box(690,110,280,150,'每层Top-128\n→2048条件Token\n保留原位置',ORANGE)+arrow(970,185,1020,185)+box(1020,110,300,150,'P1复用Post-RoPE K\n选后V投影\n紧凑Dense Cross',GREEN)+txt(60,335,'条件 K/V：4096 → 2048　｜　评分 Query：4096 → 64',25,ACID)+box(300,390,350,70,'历史在线MA：−11.594%\n12/12正',GRAY)+box(720,390,420,70,'Val30/61对象 J&F\n87.5463 → 87.6198',GRAY)
slide('上周已经解决：条件 K/V 的规则压缩与低成本评分',loc('cond')+svg(s),['导师要求：固定 Block/Window，尽量形成规则、紧凑的计算，而不是离散 Token 稀疏。','剩下的问题：已选 Block 的几何结构能否带来进一步执行收益？'],'上周原HTML / P1 · 历史独立口径，不与本周合并','四步图从 Token 网格读到紧凑 Cross，64 个评分 Query 不代表主 Cross Query。历史结果只说明上周条件压缩成立。下一步问的是选中 Block 的几何结构能否继续转化为执行收益。',0,'总览')
# P05
s=DEFS
for i,(title,c,sub) in enumerate([('选中网格\nCAT00/01/02',ORANGE,'几何 ≠ 加速'),('缓存与槽位\nKVR/TIR',ORANGE,'局部复用'),('计时＋矩阵Tile\nPROF/CFA/K01',BLUE,'主成本QK/PV'),('Self减行＋2×2恢复\nQ75→Q50→R1',GREEN,'真机净收益')]):
 s+=box(40+i*335,130,280,170,title,c)+txt(180+i*335,350,sub,20,c,'middle');
 if i<3:s+=arrow(320+i*335,215,370+i*335,215,RED)
s+=box(360,400,240,60,'B2独立实装支线',GRAY)+txt(40,70,'研究决策关系，不是精确执行日期',18,'#aaa')
slide('研究路线：从空间结构，到执行效率，再到计算量',svg(s),['能否利用几何结构？能否避免重复工作？能否减少真正参与计算的交互？','研究逐渐收敛到规则矩形 Dense，而不是不断叠加复杂执行策略。'],'CAT/KVR/MA-PROF/CFA/K01/RCR固定报告','四个节点按科学问题而不是任务日期排列。红色转折表示负结果迫使研究改问下一问题，B2 是独立 Host 实装支线。最后从 Cross 条件研究切到当前 Self 的规则减行。',0,'总览')
# P06
s=DEFS
for y in range(5):
 for x in range(5):s+=f'<rect x="{35+x*38}" y="{80+y*38}" width="34" height="34" fill="{ORANGE if 1<=x<=3 and 1<=y<=3 else "#202020"}" stroke="#555"/>'
s+=txt(110,310,'64×64 Token → 4×4 Block',19,ORANGE,'middle')
for mode,ox in [('4连通',500),('8连通',900)]:
 for y in range(3):
  for x in range(3):
   on=(x==1 and y==1) or (mode=='4连通' and (x==1 or y==1) and (x!=1 or y!=1)) or mode=='8连通';s+=f'<rect x="{ox+x*70}" y="{80+y*70}" width="62" height="62" fill="{ORANGE if on else "#202020"}" stroke="#555"/>'
 s+=txt(ox+100,325,mode+'：定义示意',22,ORANGE,'middle')
s+=box(430,385,570,65,'选中集合按 BFS 实际计算分量；点选4/8更新颜色与数量',GRAY)
slide('CAT-00：先定义条件 Block 的空间邻接',loc('cond')+'<div class="split"><div>'+svg(s)+'</div><div>'+neighbor_grid()+'<div class="figure-caption">同一对角相接集合：实际BFS分量着色</div></div></div><div class="inline-controls"><button id="v3Cat4">4连通：2分量</button><button id="v3Cat8">8连通：1分量</button><span id="v3CatDef">定义示意，非实测</span></div>',['一个节点是4×4 Token块，不是单个Token。','四连通只共享边；八连通也允许共享顶点。'],'CAT00 · 合成定义示意，不当实测','左侧先明确一个节点包含 16 个 Token。右侧比较共享边与共享顶点的邻接定义，下方选中集合由脚本 BFS 计算分量。这里的图只解释指标，不是实验热图。',1,'CAT')
# P07
s=DEFS
for i,(name,desc) in enumerate([('最大连通分量','largest / 128；孤立点单独标记'),('Row-run / 包围框','逐行连续段；填充率=选中数/框面积'),('Jaccard','J=|A∩B|/|A∪B|；同帧L0→L1另算')]):
 ox=35+i*450
 for y in range(5):
  for x in range(7):
   on=(x+y+i)%3!=0;s+=f'<rect x="{ox+x*43}" y="{85+y*43}" width="38" height="38" fill="{[ORANGE,GREEN,PURPLE][i] if on else "#202020"}" stroke="#555"/>'
 s+=txt(ox+130,335,name,23,'#fff','middle','600')+txt(ox+130,375,desc,17,'#aaa','middle')
slide('CAT-00：空间聚集、行连续与时间稳定性是三种量',loc('cond')+svg(s),['分量描述空间几何；Row-run 描述逐行可合并区间；Jaccard 描述集合继承程度。','这些指标本身不是缓存命中率，也不是计算延迟。'],'CAT00 · 包围框填充率按报告定义','三幅相同尺度的网格分别回答空间聚集、逐行连续和集合继承。孤立点、行段与交并集的标签都由示意集合定义。它们不能直接解释为缓存命中率或延迟。',1,'CAT')
# P08
b='<div class="split wide-left"><div class="media-pair"><img id="catCaseImage" class="media-img story-media" alt="真实CAT00V拓扑"><select id="catCaseSelect"><option value="compact">soapbox F92 O1 L0 · 1分量</option><option value="fragmented">soapbox F23 O2 L0 · 16分量</option><option value="temporal">时间变化真实案例</option><option value="rowrun">Row-run真实案例</option></select><button id="catConnectivity">切换4/8连通解释</button></div><div><img id="catDistribution" class="media-img story-media" alt="真实拓扑分布"><div class="figure-caption">时间Jaccard .878｜层间 .612｜最大分量 .794｜Row-run 41.16</div></div></div><div id="catCaseStats" class="figure-caption">14,228事件 · Val30/61对象 · P0；颜色不是attention权重</div>'
slide('CAT-00V：真实集合通常聚集，但碎片化不能忽略',loc('cond')+b,['最大连通分量平均包含79.4%的选中块，但平均仍有8.49个四邻域分量。','相邻帧集合较稳定；几何上存在机会，也存在明显反例。'],'CAT00/00V · 14,228事件，Val30/61对象，P0','左边是真实选择 ID 绘制的紧凑与破碎案例，右边是全部事件的真实分布。先看最大分量，再看长尾分量数和时间/层间 Jaccard。颜色只区分 Block 或分量，不是注意力权重。',1,'CAT','EVALUATED')
# P09
s=DEFS+box(20,110,230,100,'30视频 / 61对象\n14,228 ID事件',ORANGE)+arrow(250,160,285,160)+box(285,110,225,100,'拓扑低/中/高\n各选2视频',GRAY)+arrow(510,160,545,160)+box(545,110,225,100,'6视频×3帧×4层\n72真实捕获',BLUE)+arrow(770,160,805,160)+box(805,110,230,100,'P1因果捕获\npost-RoPE Q/K/V',BLUE)+arrow(1035,160,1070,160)+box(1070,110,270,100,'同一快照→D/Q/KV/H\n12-case性能筛选',GREEN)
for i in range(72):s+=f'<rect x="{35+(i%24)*43}" y="{270+(i//24)*48}" width="35" height="35" fill="{ACID if i<12 else "#33465e"}" stroke="#555"/>'
s+=txt(1100,310,'72/72 ID一致',22,GREEN,'middle')+txt(1100,350,'亮格仅表示12个性能case',17,'#aaa','middle')+txt(60,460,'Q 4096×256　K/V 7228×256　recent raw 4096×4096',21,'#ddd')
slide('CAT-01A：把真实选择结构变成公平的执行对照',loc('cond')+svg(s),['先固定真实输入，再只改变执行组织。','72例用于捕获；12例用于性能初筛。不能将采集量冒充性能重复次数。'],'CAT01A/B · 真实固定CAT01 shapes','72 小格表示真实捕获，其中 12 个高亮格才是性能初筛。四种执行组织读取同一份 P1 快照，72/72 ID 一致是正确性门。采集量不能当成性能重复次数。',1,'CAT')
# P10
parts=[];cols=[GRAY,BLUE,ORANGE,GREEN,PURPLE]
s=DEFS+matrix(70,70,500,155,4096,7228,'D：完整 Dense',GRAY,[(0,0,1,1,GRAY)])+matrix(750,70,500,155,4096,7228,'Q：四个行组，各1024行',BLUE,[(0,i/4,1,1/4,cols[i+1]) for i in range(4)])+matrix(70,285,500,155,4096,7228,'KV：四个列组，全Query',ORANGE,[(i/4,0,1/4,1,cols[i+1]) for i in range(4)])+matrix(750,285,500,155,4096,7228,'H：2×2行列联合',GREEN,[(i/2,j/2,1/2,1/2,cols[i*2+j+1]) for i in range(2) for j in range(2)])
# taller lower matrices using nested group not needed label representation clear
s+=txt(700,495,'横轴 Key=7228；纵轴 Query=4096　｜　D MKL4；候选4 task×MKL1',20,'#ddd','middle')
slide('CAT-01B：四种执行方式计算的是同一张 Attention 矩阵',loc('cross')+svg(s,530)+'<div class="formula">4×4096×7228×256 = 30.316 GFLOPs（QK+PV）</div>',['四种方式保留所有有效 Q–K 对；没有减少核心算术量。','实验检验的是空间分区与并行调度能否带来净收益。'],'CAT01 · H=2×2联合，不是Head；D=完整Dense','四张矩阵的横轴都是 Key、纵轴都是 Query。D 是完整 Dense，Q 横切四行组，KV 竖切四列组，H 是 2×2 联合。它们保留全部有效交互，比较的是调度而不是减少算量。',1,'CAT')
# P11
s=DEFS+matrix(30,100,380,160,4096,7228,'Q行分组：每行看全部Key',BLUE,[(0,0,1,.5,BLUE),(0,.5,1,.5,GREEN)])+arrow(410,180,490,180)+box(490,125,200,110,'按行直接拼接\n完整输出',GREEN)+matrix(30,320,380,90,4096,7228,'KV列分组：同一q看到K1/K2',ORANGE,[(0,0,.5,1,ORANGE),(.5,0,.5,1,PURPLE)])+box(500,305,150,100,'局部\nm₁,l₁,z₁',ORANGE)+box(500,420,150,70,'局部 m₂,l₂,z₂',PURPLE)+arrow(650,355,760,355)+arrow(650,455,760,405)+box(760,335,180,120,'公共 m\n全局归并\noutput=z/l',GREEN)+box(1030,130,280,100,'✕ 直接拼接\n局部Softmax',RED)+txt(1020,320,'m=max(mᵢ)',22,'#fff')+txt(1020,360,'l=Σexp(mᵢ−m)lᵢ',22,'#fff')+txt(1020,400,'z=Σexp(mᵢ−m)zᵢ',22,'#fff')+txt(1020,440,'recent raw重组＋同一完整输出',18,'#aaa')
slide('CAT-01B：按 Key 分区需要恢复全局 Softmax',loc('cross')+svg(s),['分区并不改变数学目标；Key 分区必须维持同一个全局归一化分母。','正确性门通过，并不能保证归并与数据准备的成本足够低。'],'CAT01稳定归并、SMR数值/排序通过 · 示意非新实测','上方行分组可按行拼接，下方列分组则必须归并同一 Query 的局部 m/l/z。红叉指出直接拼接局部 Softmax 是错误目标。数学正确性通过，并不消除 recent 重组与全局归并成本。',1,'CAT')
# P12
left=bars(['Q Dense','Q候选','KV Dense','KV候选','H Dense','H候选'],[137.94,176.89,145.92,274.64,138.12,253.63],650,430,colors=[GRAY,RED,GRAY,RED,GRAY,RED],fmt='{:.2f}')
s=DEFS
for r in range(4):
 for c in range(4):s+=box(50+c*65,70+r*70,55,50,str(r*64+c),ORANGE,'#282018',16)
s+=txt(60,390,'Token-major：0..3 / 64..67 / 128..131 / 192..195',17,'#ddd')+box(430,110,190,230,'Block-major\n\n0..15\n连续',GREEN)+txt(60,455,'调度/归并/recent重组观测：18.5 / 92.6 / 93.9 ms',18,RED)+txt(60,490,'非与总时简单相加；H条件子路径最长任务约1.02×',17,'#aaa')
slide('CAT-01B：12个真实 Case 中，分组均慢于 Dense',loc('cross')+'<div class="split"><div>'+left+'</div><div>'+svg(s,520)+'</div></div>',['数学等价成立，但几何连通不等于物理连续。','额外的调度、Packing 和归并抵消了局部并行收益；实际cache/DRAM归因尚未测量。'],'CAT01 · PC CPU四线程post-proj→输出/反馈score；0.781×/0.531×/0.545×','三组零起点配对条全部显示候选更慢。右侧同一个 4×4 Block 在 Token-major 中分成四段，Block-major 才连续。额外观测不能简单加到总时，cache/DRAM 根因没有直接测量。',1,'CAT','MEASURED')
# P13
s=DEFS+box(30,70,320,110,'A 大分量几何二分\n小分量容量合并',ORANGE)+box(390,70,320,110,'B 地址有序区间DP',ORANGE)+box(750,70,300,110,'C 阈值瓶颈直接分区',ORANGE)+arrow(1080,125,1150,125)+box(1150,70,190,110,'同一KV分区\nGPU核',GRAY)+box(200,230,350,70,'直接索引读取',BLUE)+box(800,230,350,70,'先Pack成Dense',GREEN)
s+=txt(70,370,'六个真实样本 phase3_prefix wall 中位数（ms）',21,'#fff')
for i,(name,vals) in enumerate([('kite',[4.761,7.223,7.262]),('dog',[3.969,5.554,5.671])]):
 y=410+i*65;s+=txt(60,y+25,name,19)+''.join(box(180+j*260,y-10,230,45,f'{lab} {v:.3f}',[GRAY,ORANGE,GREEN][j],'#1b1b1b',17) for j,(lab,v) in enumerate(zip(['Dense','flat','geometry'],vals)))
s+=box(1030,350,300,120,'规划 18.42→1.30 ms\nflat .043 ms\n完整路径仍慢',RED)
slide('CAT-02A-R：进一步改进拓扑规划，仍未超过强 Dense',loc('cross')+svg(s),['我们继续优化分区与规划，而非在第一次失败后立即放弃。','几何规律成立，但已测试的拓扑执行候选没有竞争性净收益。'],'CAT02AR · GPU replay；旧CAT02A原提交未核验；PARTIAL','上半是几何二分、地址区间 DP 和阈值分区三种实际操作。下半真实样本显示 flat 与 geometry 仍慢于 Dense，规划成本虽显著下降，完整路径没有反转。这里是 GPU Replay，不是手机或视频质量结果。',1,'CAT','MEASURED / PARTIAL')
# P14
s=DEFS+box(470,50,400,70,'同一个F0条件Bank＋固定层权重/位置',ORANGE)
for i,f in enumerate(['F7','F8','F9']):
 x=80+i*430;s+=box(x,180,160,65,f+' 当前Q',BLUE)+box(x+200,180,180,65,'动态history/recent',PURPLE)+box(x,300,160,75,'旧：重复K/V投影',RED)+box(x+200,300,180,75,'候选：读缓存\n再选择/Gather',GREEN)+arrow(550+i*150,120,x+250,170,ORANGE)
s+=txt(90,450,'版本 / 层 / 权重 / 位置变化 → 缓存失效',20,RED)+txt(760,450,'不缓存完整logits或Attention输出；16/16 tolerance',19,'#aaa')
slide('KVR-00：同一条件帧的投影可以跨当前帧复用',loc('cond')+svg(s),['固定条件内容和固定层权重，使投影后条件 K/V 具备复用条件。','当前帧 Query、选择集合与动态历史仍随时间变化。'],'KVR00/011 · 16/16 tolerance，非质量证明','三列分别是当前 F7/F8/F9，橙色条件 Bank 不变。旧路径重复投影，候选只读缓存，随后仍逐帧选择与 Gather。蓝色 Query 和紫色动态尾不缓存，版本条件变化会失效。',2,'复用')
# P15
s=DEFS+txt(30,50,'条件Bank → K Projection/RoPE → K cache/read → 选中K',20,ORANGE)+txt(720,50,'条件Bank → V Projection → V cache/read → 选中V',20,ORANGE)
rows=[('R0','每帧重算','选后V','0 MiB'),('R1','完整K缓存','选后V','16 MiB'),('R2','每帧重算','完整V缓存','16 MiB'),('R3','完整K缓存','完整V缓存','32 MiB'),('R4','完整K缓存','按需V＋valid bits','32.015625 MiB')]
for i,(r,k,v,cap) in enumerate(rows):
 y=85+i*70;s+=box(30,y,80,50,r,BLUE)+box(150,y,390,50,k,GREEN if '缓存' in k else GRAY)+box(720,y,390,50,v,GREEN if '缓存' in v or '按需' in v else GRAY)+box(1150,y,210,50,cap,GRAY)
s+=txt(1120,470,'R4：valid 0 → 计算写入 → 1；命中只读',18,GREEN)+txt(450,470,'统一汇入 Cross；缓存覆盖四层',19,'#ddd')
slide('KVR-01：五种缓存策略只改变条件 K/V 准备',loc('cond')+svg(s),['目标是避免重复投影，而不是复用旧 Attention 结果。','KVR-R1 是缓存策略，与后文 Q50-R1 恢复方法无关。'],'KVR011策略表 · 完整跨四层缓存容量','五行保持同一 K/V 数据流，只灰化被省去的投影并显示缓存容量。R4 的 valid 位控制按需计算和写入。它们都复用投影向量，而不是旧 Attention 输出。',2,'复用')
# P16
b='<div class="split wide-left"><div>'+bars(['R1平均','R2平均','R3平均','R4平均'],[1.963,.281,1.722,1.593],800,360,colors=[GREEN,GRAY,GRAY,GRAY],fmt='{:.3f}%')+'<div class="figure-caption">R4真实收益范围：−4.554%…+8.819%（零线跨越）</div></div><div>'+svg(DEFS+box(40,60,450,70,'R1：15/18正轮',GREEN)+box(40,155,450,70,'R2：8/18正轮',GRAY)+box(40,250,450,70,'R3：13/18正轮',GRAY)+box(40,345,450,70,'R4：12/18正轮',GRAY)+txt(40,470,'容量：16 / 16 / 32 / 32.015625 MiB',18,'#ddd'),500)+'</div></div>'
slide('KVR-01.1：命中率更高，未必意味着净收益更高',loc('cond')+b,['只缓存 K 的 R1 最稳定，但平均收益只有约2%。','KVR-02 原生接口预检失败；最终真机 RCR-08 未启用这些缓存。'],'KVR011/RCR01原生清点 · PC replay；R4范围−4.554%…+8.819%','左侧等权平均和 R4 真实范围显示波动，右侧是各策略正轮数。命中率更高的视频未必净收益更高，因此不能只用命中解释性能。KVR02 的原生接口失败保留，最终 R 不启用这些缓存。',2,'复用','MEASURED')
# P17
s=DEFS
for i in range(8):s+=box(40+i*70,70,58,55,str(i),PURPLE if i not in (2,5) else GRAY)+box(40+i*70,170,58,55,str(i) if i!=2 else '新',GREEN if i in (2,5) else PURPLE)
s+=txt(40,270,'交集原位保持；删块释放；新块填入',20,GREEN)+box(680,70,280,65,'T0 index_select＋cat',GRAY)+box(680,150,280,65,'T1 全量槽写',GRAY)+box(680,230,280,65,'T2 bitset XOR增量',GREEN)+box(1010,150,290,65,'T23 L0/L1 T0\nL2/L3 T2',ORANGE)+box(680,340,620,65,'变化>32 或版本失效 → 全量重建',RED)+txt(60,370,'逻辑写入 1056 → 164.28 MiB（−84.44%）',25,ACID)+txt(60,420,'局部Pack约省0.93 ms/frame；完整Replay区间跨零',20,RED)
slide('CAT-TIR：利用跨帧选择重合，只更新变化 Block',loc('cond')+svg(s),['高时间 Jaccard 使增量写入成为可能。','逻辑写入大幅减少，但完整 Attention 仍需执行，未证实稳定净收益。'],'CAT-TIR · 逻辑字节非DRAM实测；最终未实装','槽位图先看交集如何保持，再看删块和新块。T0/T1/T2/T23 是四种实际更新组织，阈值与版本失效会触发全量重建。逻辑写入下降不等于 DRAM 或完整 Replay 稳定收益。',2,'复用')
# P18
s=DEFS+box(50,100,250,70,'旧：保存/读取mask',GRAY)+arrow(300,135,360,135)+box(360,100,250,70,'扫描/构造选中ID',RED)+arrow(610,135,670,135)+box(670,100,250,70,'Gather feature/position',ORANGE)+box(50,250,250,70,'B2：真实升序SMR ID',GREEN)+arrow(300,285,670,285,GREEN)+box(670,250,250,70,'同一Gather与Attention',ORANGE)+txt(1030,140,'同一204 ID/层',22,GREEN)+txt(50,390,'BuildMemory 463.346 → 275.589 ms',21,'#ddd')+txt(50,430,'MA 5118.663 → 4933.035 ms',21,'#ddd')+txt(50,470,'E2E 12317.494 → 12034.917 ms（稳定门未过）',21,RED)
slide('B2：Host 的 SMR 索引构造可以简化',loc('bank')+svg(s),['直接使用已有选择 ID，避免重复构造索引；不是省掉 Gather 或 Attention。','B2 已作为后续真机共同 Host 底座，历史 E2E 收益仍不确定。'],'MVP03B · 独立历史dog-agility批次，不能加到本周17.91%','上下两条路径只在 ID 构造处不同，后续 Gather、Position 和 Attention 都保留。下方是独立历史 dog-agility 配对，不是本周四臂批次。E2E 稳定门未过，因此不能把局部降时直接当全系统结论。',2,'复用','MEASURED')
# P19
b='<div class="split"><div>'+svg(DEFS+box(80,90,220,90,'Prepare\nS64 / Pack',ORANGE)+box(400,90,220,90,'Self\nQK/PV',BLUE)+box(720,90,220,90,'Cross\nQK/PV',PURPLE)+box(1040,90,220,90,'FFN',GRAY)+txt(80,270,'计时括号绑定到单层MA模块',22,'#ddd')+txt(80,330,'S64 6–7 ms；K/V Pack 4.2–5.1 ms',20,ORANGE)+txt(80,380,'属于Prepare相关分项，不再叠加',18,'#aaa'),430)+'</div><div>'+bars(['Self','Cross','FFN','Prepare'],[31,46,13,9],650,410,colors=[BLUE,PURPLE,GRAY,ORANGE],fmt='{:.0f}%')+'</div></div><div class="figure-caption">Self+Cross QK/PV约429 ms；相对未插桩R0约63.8%（混合测量口径仅描述）</div>'
slide('Profiling：主要成本不是 Selector 或 Packing',loc('self')+b,['PC Replay 显示大矩阵的 QK/PV 才是主要成本。','继续优化准备阶段的收益上限有限，因此开始研究核心 Attention。'],'MA-PROF01 · PC四层Replay，不是Mate80细粒度profiling','左侧括号把计时区间绑定到真实模块，右侧是四层占比。S64 与 Pack 是 Prepare 的分项，不能再加一次。QK/PV 的主成本使研究转向核心 Attention，而非继续优化选择器。',3,'核心计算','MEASURED')
# P20
s=DEFS
for y in range(8):
 for x in range(8):s+=f'<rect x="{40+x*42}" y="{60+y*42}" width="38" height="38" fill="{BLUE if (x==4 and y==4) or (abs(x-4)<=1 and abs(y-4)<=1) else "#243449"}" stroke="#555"/>'
s+=txt(60,440,'蓝Query：全局4096 Key；亮框：9×9≤81 Key',19,BLUE)+box(470,70,250,80,'局部风险门\n72/72违反',RED)+box(790,70,500,70,'全交互Self SDPA 45.39→38.00 ms',GREEN)+box(790,170,500,70,'四层MA 681.45→653.91 ms',GREEN)+box(790,270,500,70,'Cross行块512 675.15→691.83 ms',RED)+txt(820,390,'2/9正；离线风险门≠J&F',19,'#aaa')
slide('CFA-00：当前帧 Self 具有全局依赖，局部窗口不能随意替代',loc('self')+svg(s),['局部窗口省掉的是真实交互，不一定是无用交互。','保留全局依赖的成熟 SDPA 有正收益，简单缩小 Key 支持存在质量风险。'],'CFA00 · 离线风险门非J&F；未运行完整视频质量','网格对比一个 Query 的全局 Key 与局部窗口，被省掉的是实际交互。72/72 风险门违反说明简单缩小支持有风险。成熟全交互 SDPA 的独立对照仍有正收益，不能与 Cross 行块实验混成同一结论。',3,'核心计算')
# P21
b='<div class="split wide-left"><div><img id="cfaCounterexample" class="media-img story-media" alt="goat F08 L1 Q758/759真实支持反例"><div class="figure-caption">cos=.958｜Top64 Jaccard=.580｜共同质量≈.405</div></div><div>'+bars(['L0','L1','L2','L3'],[198,189,43,67],580,290,colors=[BLUE,BLUE,BLUE,BLUE],fmt='{:.0f}/256')+svg(DEFS+box(40,20,440,60,'qᵢ / qⱼ → 各自完整4096 Key概率行',BLUE)+box(40,100,440,60,'Top64交集与差集；晚层小组≠全组union小',GRAY),180)+'</div></div>'
slide('CFA-01：相邻 Query 的 Key 依赖不完全相同',loc('self')+b,['相近的 Query 可以关注不同的 Key；向量相似、概率相似、输出相似不能划等号。','依赖有规律，但不能简单按空间邻近冻结 Key 集合。'],'CFA01 · goat F08 L1 Q758/759真实诊断；非完整因果质量','左侧真实反例显示两个 Query 向量很相似，却有不同的 Top64 支持。右侧四层 95% mass 中位 Block 数说明晚层支持更集中，但单 Query 集中不代表全组 union 也小。向量、概率和输出相似必须分别验证。',3,'核心计算','EVALUATED')
# P22
s=DEFS+box(30,60,210,70,'Q空间/依赖分组',BLUE)+arrow(240,95,280,95)+box(280,60,190,70,'TopKey支持\n组内union',ORANGE)+arrow(470,95,510,95)+box(510,60,160,70,'Gather',ORANGE)+arrow(670,95,710,95)+box(710,60,180,70,'多个小SDPA',RED)+arrow(890,95,930,95)+box(930,60,180,70,'Scatter/恢复',RED)+box(1160,60,180,70,'union扩张',RED)
s+=box(80,210,500,100,'旧：Wₒ(Wₒz+b)+b\n修正：只一次Output Projection',GREEN)+txt(110,345,'72/72严格数值通过',21,GREEN)+box(720,210,560,100,'固定：780.269→1118.988 ms\n自适应：771.308→1104.948 ms',RED)+txt(760,355,'216串行配对皆慢；360含独立Self等另口径',18,'#aaa')+txt(80,440,'理论规划成本与实测边界分标；质量NOT_RUN',20,'#ddd')
slide('CFA-02/02.1：共享 Key 支持减少理论工作，却增加执行碎片',loc('self')+svg(s),['修正实现错误后，预计算计划仍未获得净收益。','不规则 Gather、多个 SDPA 与 Scatter 使理论稀疏度无法直接转化为延迟。'],'CFA021 · 216/360口径不混用；质量NOT_RUN','上方从 Query 分组读到组内 union、Gather、多 SDPA 和 Scatter，执行碎片清晰可见。左下先修正重复 Output Projection，再讨论性能。两个同批负例和计数口径分别列出，质量阶段没有运行。',3,'核心计算','MEASURED')
# P23
s=DEFS+matrix(40,70,480,330,4096,4096,'完整Self 4096×4096；Q tile行块 × KV tile列块',BLUE,[(0,0,.25,.25,ACID),(.25,0,.25,.25,ORANGE),(.5,0,.25,.25,GREEN),(.75,0,.25,.25,PURPLE)])
for i in range(3):s+=box(650+i*210,90,180,65,f'KV{i+1}',[ORANGE,GREEN,PURPLE][i])+(arrow(830+i*210,122,860+i*210,122) if i<2 else '')
s+=box(800,230,240,90,'更新 m / l / z',BLUE)+box(800,360,240,70,'输出 z/l',GREEN)+txt(60,455,'PyTorch CPU Flash路径：Q split=256，KV split=512；单头d256',20,'#ddd')+txt(650,455,'外部无需物化整个score矩阵',20,GREEN)
slide('K-01：成熟 Dense Kernel 已经避免了显式大矩阵物化',loc('self')+svg(s),['成熟 CPU Flash SDPA 已使用分块与 online softmax。','因此，自写循环或改变分块顺序必须与成熟实现公平比较。'],'K01/CFA00 · 已核查源码机制，不宣称逐指令或手机kernel实现','左图标出 Q tile 行块和按列遍历的 KV tile。右侧同一行块依次更新 m/l/z，最后得到 z/l，不在外部保存完整 score。该机制来自已核查源码，不是逐指令或手机 Kernel 结论。',3,'核心计算')
# P24
s=DEFS+matrix(30,60,350,180,4096,4096,'Query-major：每Q tile遍历KV',BLUE,[(0,0,1,.25,BLUE)])+matrix(500,60,350,180,4096,4096,'KV-major：partial后全局归并',ORANGE,[(0,0,.25,1,ORANGE)])+matrix(970,60,350,180,4096,4096,'Hierarchical：分组归并',GREEN,[(0,0,.5,.5,GREEN),(.5,.5,.5,.5,PURPLE)])+txt(30,285,'Host代理＋额外调度/partial；GPU Triton另标',19,'#aaa')
left=bars(['CPU候选','CPU成熟'],[64.289,40.997],600,230,colors=[RED,GREEN],fmt='{:.3f} ms').split('>',1)[1].rsplit('</svg>',1)[0]
right=bars(['GPU候选','GPU成熟'],[6.009,2.345],600,230,colors=[RED,GREEN],fmt='{:.3f} ms').split('>',1)[1].rsplit('</svg>',1)[0]
s+='<g transform="translate(40,300)">'+left+'</g><g transform="translate(720,300)">'+right+'</g>'+txt(230,535,'+57.170%',19,RED,'middle')+txt(920,535,'+156.339%',19,RED,'middle')
slide('K-01：我们尝试三种组织方式，但没有超过成熟 Kernel',loc('self')+'<div>'+svg(s,560)+'</div>',['改变执行组织没有减少必要交互，候选也未超过当前强对照。','下一步不再拆碎大矩阵，而是在成熟矩形 Dense 中减少实际参与计算的 Query。'],'K01 · CPU/GPU独立零基线，不同轴；未证明所有自写kernel均无效','三种矩阵组织只改变遍历和归并，没有删除必要交互。下方 CPU 与 GPU 使用各自零基线，候选都慢于成熟实现。它们是否定当前候选的证据，不是对所有自写 Kernel 的普遍否定。',3,'核心计算','MEASURED')
# P25
s=DEFS+matrix(30,70,300,150,4096,4096,'同尺寸切4块：交互不减',GRAY,[(0,0,.5,.5,GRAY),(.5,.5,.5,.5,GRAY)])+matrix(430,95,300,125,2048,4096,'Self减行：保留全KV',BLUE)+matrix(830,95,300,125,4096,7192,'Cross减行/Recent减列\nSMR反馈额外依赖',ORANGE)
rows=[('Self Q75','37.347→28.988 ms',GREEN),('Self Q50','37.182→19.732 ms',GREEN),('Cross Q75+完整SMR','82.168→76.029 ms',GREEN),('weighted SMR','82.816→68.333 ms；dog L1替换35个',RED),('Recent75/50','收益不稳 / 局部风险未过',RED)]
for i,(a,b,c) in enumerate(rows):s+=box(60,285+i*42,300,36,a,GRAY,'#1b1b1b',16)+box(400,285+i*42,720,36,b,c,'#1b1b1b',16)
slide('RCR-01：从改变执行方式，转向减少真实交互量',loc('self')+svg(s),['Self Query 减量出现明确局部速度信号，但原局部误差筛查未过。','选择较简单的规则 Self 减量进入真实视频验证；Cross/Recent 的反馈语义暂不改变。'],'RCR01/02 · 固定真实post-proj replay，非全模型质量','上方矩阵区分“切分执行”和“减少真实交互”。下方是 RCR01 各轴自己的局部配对，不拼成系统加速曲线。Self 有速度信号但误差筛查未过，Cross/Recent 还牵涉 SMR 反馈，因此先验证规则 Self。',4,'Query减量')
# P26
s=DEFS+box(390,35,620,55,'共同：全量输入QKV Projection＋RoPE；K/V不删',BLUE)
for i,(mode,label) in enumerate([('q100','Q100：4096×4096'),('q75','Q75：3072×4096'),('q50','Q50：2048×4096')]):
 x=100+i*430;s+=qgrid(x,125,mode)+txt(x+95,345,label,21,BLUE,'middle')+box(x-20,375,280,60,'一次OutProj → 恢复4096×256',GREEN,'#1b1b1b',17)+txt(x+95,475,'＋各自原Xᵢ residual',18,GRAY,'middle')
slide('RCR-02：Q75 与原 Q50 如何实际减少 Self Query',loc('self')+svg(s),['同一2×2空间单元，保留代表 Query 进行一次矩形 Attention。','恢复的是投影后的更新 U，而不是原 residual、K/V 或注意力矩阵。'],'RCR02 · Q75/旧Q50同轮比较，不虚构先后','三组 2×2 网格中实色代表真实计算，空心位置没有计算。横轴 Key 始终 4096，只有 Self 行数改变。绿色恢复发生在一次 Output Projection 后，灰色 residual 走原旁路。',4,'Query减量')
# P27
left=bars(['P1','Q75','原Q50'],[93.393174,92.963,91.536163],600,300,colors=[GRAY,GREEN,RED],fmt='{:.3f}')
s=DEFS+box(30,40,520,70,'Q75六视频PC：−.109 pp\n8/9正，严格门FAIL',RED)+box(30,160,520,90,'Mate80 MA\n4519.827→4281.068 ms（−5.28%）',GREEN)+box(30,300,520,90,'E2E 11233.665→11016.780 ms\n−1.93%，区间跨0',RED)+txt(30,440,'RCR04六视频质量 −.133 pp；独立历史批次',18,'#aaa')
slide('Q75 真机可行，而原 Q50 暴露恢复质量问题',loc('self')+'<div class="split"><div>'+left+'<div class="figure-caption">soapbox J&F：Q50 −1.857 pp</div></div><div>'+svg(s,480)+'</div></div>',['Q75 的保守减量通过质量筛选并获得真机收益。','要进一步保留50% Query，关键不是更激进地删点，而是更准确地恢复缺失更新。'],'RCR02/03/04 · 历史独立批次','soapbox 三个点显示 Q75 与原 Q50 的质量差异，Q50 越过质量门。右侧 RCR04 是独立 Mate 80 批次，MA 正向但 E2E 区间跨零。下一步针对恢复误差，而不是继续减少代表。',4,'Query减量','EVALUATED / MEASURED')
# P28
s=DEFS+box(30,45,150,55,'qᵢ / qⱼ',BLUE)+arrow(180,72,230,72)+box(230,45,190,55,'完整Key → P',ORANGE)+arrow(420,72,470,72)+box(470,45,190,55,'V加权 → U',GREEN)+txt(720,75,'Q距离 ≠ 概率TV',20,RED)
# F anchors
s+=txt(40,160,'F：长度6；锚0/2/5',21,'#fff')
for i in range(12):s+=box(40+i*55,190,45,45,str(i),BLUE if i in (0,2,5,6,8,11) else GRAY)
s+=txt(40,285,'D：长度12；按post-RoPE Q最大缝切5+7 / 6+6 / 7+5',20,'#fff')+box(40,320,330,55,'0…5｜首/中/尾代表',ORANGE)+box(390,320,350,55,'6…11｜首/中/尾代表',ORANGE)+txt(40,425,'I：同F锚，按距离线性插值；尾4组0/3',20,'#fff')+box(800,175,420,80,'真实seam样本：73/96命中\n但不是更新等价',RED)+txt(800,340,'三方案均2048代表',22,GREEN)+txt(800,390,'恢复还取决于完整K、V与OutProj',19,'#aaa')
slide('RCR-05：利用 Query–Key 依赖尝试更合理的代表选择',loc('self')+svg(s),['前期空间连通性与 Self 依赖研究启发我们改进代表选择和更新恢复。','用 post-RoPE Q 距离选择切缝，但最终更新还取决于完整 K、V 与输出投影。'],'RCR05/CFA01 · 示意切分按源码；启发关系不冒充已证明因果','上方先区分 Q 距离与概率距离。F 的固定锚点、D 的真实 Q 距离切缝和 I 的插值是三种不同操作。它们都保留 2048 代表，73/96 切缝命中也不等于最终更新等价。',4,'Query减量')
# P29
left=bars(['F','D','I'],[1.6276,1.5809,1.1942],600,400,colors=[ORANGE,ORANGE,GREEN],fmt='{:.4f}%')
right=bars(['F','D','I'],[3.603,2.172,1.899],600,400,colors=[RED,RED,RED],fmt='−{:.3f} pp')
slide('RCR-05：局部误差改善，仍未通过视频质量门',loc('self')+'<div class="split"><div>'+left+'<div class="figure-caption">D的TV改善8/8；更新误差仅4/8</div></div><div>'+right+'<div class="figure-caption">原Q50 −1.857 pp；质量门 −1 pp；三者FAIL；性能NOT_RUN</div></div></div>',['更接近的 Q 或更小的概率距离，不保证恢复后的任务输出更准确。','沿一维行恢复没有解决质量问题，下一步回到二维空间结构。'],'RCR05 · 局部诊断与全长质量不同测量范围','左图是局部更新相对 residual 的误差，右图是全长视频 J&F 下降。I 的局部均值最好，却仍未通过任务质量门。后续性能没有运行，因此转向二维结构，而不是宣称性能失败。',4,'Query减量','EVALUATED / NOT_RUN')
# P30
s=DEFS
for i,(mode,name) in enumerate([('r0','R0：B/C←U_A'),('r1','R1：B/C←(U_A+U_D)/2'),('r2','R2：真实四邻域平均')]):
 ox=60+i*450
 if mode!='r2':
  s+=qgrid(ox+80,100,'q50')+arrow(ox+125,165,ox+235,165,GREEN)+arrow(ox+125,165,ox+125,265,GREEN)+(arrow(ox+355,165,ox+235,165,GREEN)+arrow(ox+355,165,ox+125,265,GREEN) if mode=='r1' else '')+txt(ox+170,335,name,21,GREEN,'middle')+txt(ox+170,375,'保留点Û=U；最终Xᵢ+Ûᵢ',17,GRAY,'middle')
 else:
  for y in range(5):
   for x in range(5):
    keep=(x+y)%2==0;s+=box(ox+x*62,80+y*55,52,45,'A/D' if keep else '·',BLUE if keep else GRAY,'#24405f' if keep else '#181818',14)
  s+=arrow(ox+150,240,ox+180,205,GREEN)+arrow(ox+210,240,ox+180,205,GREEN)+arrow(ox+180,145,ox+180,200,GREEN)+arrow(ox+180,310,ox+180,210,GREEN)+txt(ox+130,420,'内部4邻居；边缘2/3；无环绕',18,GREEN,'middle')
s+=txt(70,480,'R1非双线性；R2内部Laplacian/4仅代数恒等式',19,'#aaa')
slide('RCR-06：固定棋盘格采样，只比较三种二维更新恢复',loc('self')+svg(s),['三种方法计算相同的2048个代表 Query；唯一变化是缺失位置更新的恢复。','R1只需块内两个代表；R2引入跨块四邻域。'],'RCR06 reconstruction.py · A/D主对角；R2边缘按实际邻居归一','三列使用同一 A/D 棋盘格采样，只改变绿色恢复箭头。R0 复制 A，R1 共享 A/D 均值，R2 明确画出内部四邻域和边缘规则。R1 不是双线性，R2 的 Laplacian 关系只是代数恒等式。',4,'Query减量')
# P31
s=DEFS
vals=[93.393174,91.536163,92.963,92.787384,92.977774];labs=['P1','旧Q50','Q75','R1','R2']
for i,(l,v) in enumerate(zip(labs,vals)):
 x=150+i*245;y=440-(v-91.4)*70;s+=f'<circle cx="{x}" cy="{y}" r="11" fill="{GREEN if l in ("R1","R2") else (RED if l=="旧Q50" else GRAY)}"/>'+txt(x,y-22,f'{v:.6f}',17,'#fff','middle')+txt(x,490,l,18,'#ddd','middle')
s+=f'<line x1="70" y1="{440-(92.393174-91.4)*70}" x2="1330" y2="{440-(92.393174-91.4)*70}" stroke="{RED}" stroke-dasharray="8 6"/>'+txt(1260,365,'−1 pp门',17,RED,'middle')
slide('RCR-06：二维恢复显著缓解原 Q50 的质量退化',loc('self')+'<div class="split"><div><img id="rcr06MeanP99" class="media-img" style="height:220px" alt="两F7四层R0/R1/R2真实Mean与P99"></div><div class="figure-caption">R1 Mean/P99改善8/8；仍有28.32%–34.03%位置比R0差。<br>soapbox L2最大：R1 42.439%＞R0 40.617%。<br>49,152诊断行＝2 F7×4层×2048×3，不是独立视频数。</div></div>'+svg(s,280),['在不增加代表 Query 数量的情况下，R1/R2 改善缺失更新的近似。','固定采样、改变恢复，使原 Q50 重新通过困难视频的质量门。'],'RCR06 · 49,152诊断行；真实soapbox全长质量独立','先看两 F7、四层的 Mean/P99 与尾部反例，均值改善并非逐点改善。下方 soapbox 点图固定采样、只比较恢复方法，R1/R2 回到质量门内。诊断行数与独立视频数严格区分。',4,'Query减量','EVALUATED')
# P32
s=DEFS+box(30,60,330,100,'R1：块内一次均值共享\n约.524M FLOPs/层\n逻辑约1 MiB',GREEN)+box(410,60,380,100,'R2：四邻域Gather/掩码/归约\n约4.194M FLOPs/层\n逻辑约8 MiB',ORANGE)+txt(40,220,'逻辑张量，不是DRAM',18,'#aaa')+box(870,60,450,100,'R1六视频相对P1\n−.045846 pp',GREEN)+box(870,200,450,80,'R2仅两视频覆盖\n不造六视频点',GRAY)+box(40,330,580,80,'同批soapbox：R2 vs R1 +.871%不确定\ndrift：R2慢2.072%',RED)+box(750,330,570,80,'历史R1 vs Q75固定F7\n6.44462% / 6.62039%降时',GRAY)
slide('RCR-07：为什么最终选择更简单的 R1，而不是 R2？',loc('self')+svg(s),['R2的局部恢复更精细，但没有表现出一致的额外性能收益。','R1以更简单的计算组织、完整六视频覆盖和可验证净收益成为真机候选。'],'RCR06/07 · 两个批次不能直接拼差；R2非永久淘汰','左侧比较两种恢复的实际 Gather 与归约组织，逻辑 FLOPs 和 MiB 不是 DRAM。右上强调 R1 有六视频覆盖，R2 只有两视频。右下同批结果有正有负，所以选择 R1 是覆盖与一致净收益决策。',4,'Query减量')
# P33
s=DEFS+box(20,65,170,60,'当前X 4096',BLUE)+arrow(190,95,230,95)+box(230,65,200,60,'全量QKV＋RoPE',BLUE)+arrow(430,95,470,95)+box(470,65,180,60,'Q Gather A/D\n2048×256',BLUE)+box(700,65,170,60,'K/V\n4096×256',BLUE)+arrow(650,95,730,155)+box(500,155,230,60,'矩形Self 2048×4096',BLUE)+arrow(730,185,770,185)+box(770,155,180,60,'一次OutProj',GREEN)+arrow(950,185,990,185)+box(990,155,200,60,'R1恢复4096\n＋原X residual',GREEN)
s+=box(20,285,190,60,'F0条件Bank',ORANGE)+arrow(210,315,250,315)+box(250,285,190,60,'P1 K投影/RoPE\nS64评分',ORANGE)+arrow(440,315,480,315)+box(480,285,180,60,'Top128 Block\n选K/V 2048',ORANGE)+box(710,285,180,60,'动态尾5144',PURPLE)+arrow(660,315,720,350)+arrow(890,315,920,350)+box(920,350,230,60,'Cross 4096×7192',ORANGE)+arrow(1150,380,1190,380)+box(1190,350,160,60,'residual/FFN\n下一层',GRAY)+arrow(1090,215,1090,280,GREEN)+txt(60,450,'B2 Direct IDs / SMR recent raw：虚线反馈；KVR/CAT/TIR/CFA/K01不实装',18,'#aaa')+txt(60,490,'四层Self QK/PV GFLOPs：E/S/Q/R = 68.719 / 68.719 / 51.540 / 34.360',20,ACID)
slide('最终方法：Cross 减列 + Self 减行，两条正交优化路径',loc('self')+svg(s,520),['SCMA压缩条件Memory；Q50-R1压缩当前帧 Self Query，并恢复全分辨率更新。','保留成熟规则 Dense、完整 Self K/V 与 Cross Query，不需要重新训练。'],'RCR08/P1/B2 · 实装P1+B2+Q50-R1；F7起四层','蓝色主路径先全量投影，再把 Self Q 减到 2048，恢复后产生完整 Cross Q。橙色条件路径减列到 2048，与紫色动态尾组成 7192 Key。最终实装只有 P1+B2+Q50-R1，其他候选不在这条路径中。',5,'最终真机')
# P34
s=DEFS
for i,(arm,q,k) in enumerate([('E',4096,9240),('S',4096,7192),('Q',3072,7192),('R',2048,7192)]):s+=box(30,65+i*75,220,55,f'{arm}：Self Q {q}',BLUE if arm!='E' else GRAY)+box(270,65+i*75,220,55,f'Cross Key {k}',ORANGE)
orders=['ESRQ','SQER','QRSE','REQS']
for i,o in enumerate(orders):s+=box(600,65+i*75,300,55,o+'：F0–6未干预 / F7–17计时',GRAY,'#1b1b1b',16)
s+=txt(600,400,'16作业288帧；每臂44稳态帧；n=4轮',19,'#ddd')+box(990,65,340,80,'质量覆盖：S/Q历史836帧\nR新418帧；E新209帧三视频',GRAY)+box(990,190,340,70,'其余E：DEFERRED',RED)+txt(990,340,'R MA最大误差2.81334e−5',17,'#aaa')+txt(990,375,'S07紧凑输出524288元素',17,'#aaa')
slide('RCR-08：同批四臂实验验证累计收益',loc('self')+svg(s),['只运行一批平衡顺序四臂实验，避免重复双组 ABBA。','计时配对以轮为单位，质量评价以完整因果视频为单位。'],'RCR08 FROZEN_PLAN/原始CSV · E=研究原EfficientSAM2+共同host，不是stock SAM2','左侧四臂明确真实矩阵形状，右侧四种平衡顺序控制运行影响。计时以轮配对，质量以完整因果视频评价。E 的覆盖只有三视频，缺失位置保持 DEFERRED。',5,'最终真机')
# P35
b='<div class="split"><div>'+bars(['E','S','Q','R'],[4616.23,4250.46,3980.36,3788.67],650,200,colors=[GRAY,GRAY,GRAY,ACID],fmt='{:.2f}')+'</div><div>'+bars(['E','S','Q','R'],[10822.05,10465.97,10192.82,10024.05],650,200,colors=[GRAY,GRAY,GRAY,ACID],fmt='{:.2f}')+'</div></div>'+svg(DEFS+txt(40,45,'Q→R四轮MA：4.302 / 2.483 / 5.637 / 6.824%（全部正向）',21,GREEN)+txt(40,95,'直接配对 MA：E→S 7.89%｜S→Q 6.35%｜Q→R 4.81%｜E→R 17.91%',19,'#ddd')+txt(40,145,'E→R E2E 7.37%；不能串加',19,'#ddd')+box(850,25,180,65,'Predict\nR 2672.25 ms',GRAY)+txt(1040,65,'⊂',28,'#aaa')+box(1080,25,130,65,'完整MA',BLUE)+txt(1220,65,'⊂ 原生E2E',22,'#aaa'),180)
slide('RCR-08：最终方案在 Mate 80 获得实际净收益',b,['完整 MA 相对项目原 EfficientSAM2 降时17.91%，四轮全部正向。','原生 E2E 降时7.37%，但仍约10秒/帧，不是实时系统。'],'RCR08原始CSV · Mate80 CPU FP32四线程n=4；E2E不含UI/传输/初始化；温度/系统Lite未知','上方两张零基线图分别看 MA 和原生 E2E，不能混用。下方四轮 Q→R 全部正向，Predict 是 MA 的嵌套子区间。约 10 秒每帧说明净收益不等于实时。',5,'最终真机','MEASURED')
# P36
vals=[-.0656,-.0743,-.5984,.5638,-.0669,-.1196];labs=['dog','drift','soapbox','bike','kite','goat']
s=DEFS+txt(40,45,'六视频 R−S J&F（pp）',22,'#fff')
for i,(l,v) in enumerate(zip(labs,vals)):
 y=85+i*55;x0=500;end=x0+v*350;s+=txt(40,y+25,l,18)+f'<line x1="{x0}" y1="{y+15}" x2="{end}" y2="{y+15}" stroke="{GREEN if v>=0 else RED}" stroke-width="14"/>'+txt(end+(15 if v>=0 else -15),y+22,f'{v:+.4f}',17,'#fff','start' if v>=0 else 'end')
s+=f'<line x1="500" y1="70" x2="500" y2="440" stroke="#aaa"/><line x1="{500-350}" y1="70" x2="{500-350}" y2="440" stroke="{RED}" stroke-dasharray="8 6"/>'+txt(130,475,'−1 pp门',17,RED)
s+=box(850,60,450,100,'六视频等权 J&F\nS 84.815878｜Q 84.682804｜R 84.755722',GRAY)+box(850,200,450,100,'共同三视频 E/S/Q/R\n78.337725 / 78.415522\n78.250471 / 78.171895',GRAY)+box(850,340,450,90,'kite绝对J&F 44.361\nF49 R−S −6.319 pp\nF45 R−Q −5.482 pp',RED)
slide('RCR-08：50% Self Query 减量后，六视频相对质量门通过',s if False else svg(s)+'<div class="figure-caption">私有版困难帧缩略图：kite F49 / F45；公开版仅保留指标与索引</div>',['六视频 R 相对 SCMA 平均下降0.060pp，逐视频均通过预登记相对门。','困难视频仍存在明显单帧误差；共同三视频与六视频结果不能混算。'],'RCR08全帧/逐视频质量 · 对象1、去首尾、等权；不是Val30；E未跑其余三视频','左图六个差值都在预登记 −1 pp 门内，但有正有负。右上六视频与右下共同三视频使用不同覆盖，不能混算。困难帧和 kite 的绝对低质量说明平均门通过不代表每帧都好。',5,'最终真机','EVALUATED')
# P37 reuse exact media runtime
b='<div class="video-lab"><div class="card"><img id="frameImage" class="media-img frame-img" alt="六面板同帧真实预测"></div><div class="card controls"><select id="videoSelect"></select><div class="frame-buttons"><button id="prevFrame">←</button><b id="frameLabel">F007</b><button id="nextFrame">→</button></div><input id="frameSlider" type="range" min="0" max="59" value="7"><div id="frameMetrics" class="note-box"></div><button id="playSequence" class="video-button small-button">播放当前视频</button><button id="playCombined" class="video-button small-button secondary">播放合集</button><button id="jumpF7">F7</button><button id="jumpWorst">最差帧</button></div></div>'
slide('真实视频分割效果：同一帧观察四种方法',b,['六个真实视频，按同一原始帧同步比较 RGB、GT 与四种方法。','F7起干预；10fps为离线播放速度，不代表设备推理帧率。'],'RCR08媒体索引、v2私有交互资产 · RGB|GT|E/S|Q|R；E缺失DEFERRED','六个序列共用同一原始帧编号，图像与每臂 J/F/J&F 同步。先看 F7 干预起点，再跳到最差帧或播放完整视频。10 fps 只是离线播放速度，不是设备推理帧率。',5,'最终真机','MEASURED / INTERACTIVE')
# P38
s=DEFS+box(30,60,330,160,'保留\nSCMA+B2+Q50-R1\n独立研究候选',GREEN)+box(400,60,330,160,'暂缓\nCAT / KVR/TIR\nCFA/K01 / R2\n更激进Q减量',ORANGE)+box(770,60,330,160,'未解决\n全量质量覆盖\n系统剩余瓶颈',RED)+txt(60,300,'R E2E 10024 ms',22,'#fff')+f'<rect x="60" y="330" width="378" height="65" fill="{BLUE}"/><rect x="438" y="330" width="622" height="65" fill="{GRAY}"/>'+txt(90,372,'MA 3789',20,'#fff')+txt(470,372,'其余6235 ms',20,'#fff')+txt(60,445,'理想MA=0且其余不变，仍约6.24 s；不是性能预测',20,RED)+txt(60,490,'下一步：扩大真实质量覆盖；定位Encoder/Decoder/Host剩余瓶颈',20,GREEN)+txt(650,520,'n=4｜六视频对象1｜HWM R5579580 > Q5499812 KiB｜温度/系统库UNKNOWN｜Host -O0 -g',16,'#aaa')
slide('研究结论：保持规则计算，减少必要计算，验证真实收益',svg(s,550),['前期空间结构研究为方向提供启发，直接证据支持二维恢复与真机净收益。','当前成果是独立研究候选；全量质量、系统剩余瓶颈与实时部署仍待验证。'],'RCR08/全部研究决策 · 后续只提出计划，不自动执行','左侧区分保留、暂缓和未解决，暂缓表示现有实证不足。右侧 E2E 条显示即使理想消除 MA，其他成本仍存在。最后逐项保留样本、内存、温度和系统库限制，不宣称生产部署。',5,'最终真机','RESEARCH DECISION')
assert len(S)==38,len(S)
main='<main id="slides">'+''.join(S)+'</main>'
base=re.sub(r'<main id="slides">.*?</main>',main,base,flags=re.S)
base=base.replace('EfficientSAM2 · 科研机制与证据链 · 第二版','EfficientSAM2 · 本周科研汇报')
css='''<style>
.section-head{margin-bottom:4px}.section-head h1{font-size:34px}.slide{padding-top:14px}.location-strip{height:54px}.location-strip .main-svg{height:54px}.main-svg{width:100%;height:470px}.screen-copy{position:absolute;left:64px;right:64px;bottom:46px}.screen-text{font-size:17px;line-height:1.3;color:#ddd;margin:3px 0}.figure-caption{font-size:16px;line-height:1.35;color:#ccc;text-align:center;margin:5px}.split{display:grid;grid-template-columns:1fr 1fr;gap:20px;align-items:start}.split.wide-left{grid-template-columns:3fr 2fr}.story-media{height:380px}.media-pair{display:grid;grid-template-columns:1fr;gap:4px}.inline-controls{display:flex;gap:15px;align-items:center;justify-content:center}.inline-controls button,.controls button{background:#282828;color:#fff;border:1px solid #666;border-radius:8px;padding:8px 12px}.formula{text-align:center;padding:8px;margin:2px}.frame-img{height:470px}.video-lab{grid-template-columns:1fr 350px}.controls select{margin:5px 0}.small-button{margin:6px 0;padding:10px}.note-box{font-size:12px;padding:8px}.card{overflow:visible}.scope-line{bottom:9px;padding-top:5px}.eyebrow{margin-bottom:3px}.media-img{object-fit:contain}.main-svg text{font-family:Arial,"Microsoft YaHei",sans-serif}.neighbor-grid{display:grid;grid-template-columns:repeat(7,38px);gap:5px;justify-content:center;margin:100px auto 20px}.neighbor-grid i{width:38px;height:38px;background:#202020;border:1px solid #555;border-radius:4px}.neighbor-grid i.selected{background:#E1FD09}
</style>'''
base=base.replace('</head>',css+'</head>')
(R/'report.public.work.html').write_text(base,encoding='utf-8')
(R/'report.private.work.html').write_text(base,encoding='utf-8')
print(json.dumps({'slides':len(S)}))
