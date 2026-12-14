from pathlib import Path
from bs4 import BeautifulSoup
import shutil

ROOT=Path(__file__).resolve().parents[5]
V3=ROOT/'.wr02/research/weekly/2026-12-14/v3'
OUT=ROOT/'.wr02/research/weekly/2026-12-14/v4'
SAMPLE=ROOT/'reference_style/EfficientSAM2_style_reference_sample.html'
soup=BeautifulSoup(SAMPLE.read_text(encoding='utf-8'),'html.parser')
slides=soup.select('.slide')
for f in ['build_offline_report.py','audit_offline_report.py','validate_v2_interactions.mjs','report-data.json','media-public.json','media-private.json']:
    shutil.copy2(V3/f,OUT/f)
shutil.copytree(V3/'assets',OUT/'assets',dirs_exist_ok=True)

def head(n,eyebrow,title,lead,tag='MEASURED'):
    return f'''<div class="section-head"><div><div class="eyebrow">{n:02d} · {eyebrow}</div><h1>{title}</h1><p class="lead">{lead}</p></div><span class="tag acid-tag">{tag}</span></div>'''
def scope(a,b):
    return f'<div class="scope-line"><span>{a}</span><span>{b}</span></div>'
def insights(a,b,c):
    return f'<div class="grid cols-3 foot-insights"><div class="insight"><strong>观察</strong><p>{a}</p></div><div class="insight"><strong>解释</strong><p>{b}</p></div><div class="insight focus"><strong>决策</strong><p>{c}</p></div></div>'

model=f'''<section class="slide active" id="slide-01" data-source="P1 / RCR08 · F7真实shape示例" data-notes="先看系统尺度，再进入四层Memory Attention。Cross只压缩条件K/V，Self只减少当前Query行。S64用于评分，正式Cross仍保留4096个Query。">{head(1,'MODEL POSITION · TWO ORTHOGONAL PATHS','优化分别发生在 Cross 的条件 K/V 和 Self 的当前 Query','模型、权重与因果反馈保持冻结；SCMA 与 Q50-R1 分别作用于两条数据流。','SCHEMATIC')}
<div class="card model-card"><div class="card-title"><div><h2>系统 → 四层 Memory Attention → 单层双路径</h2><p class="small">F7 示例 · 实线数据流 / 虚线反馈 · 亮黄绿为当前优化位置</p></div><span class="tag">FROZEN MODEL</span></div>
<svg class="svg-diagram" viewBox="0 0 1400 360"><defs><marker id="a" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0 0L0 6L7 3z" fill="#aaa"/></marker><marker id="aa" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0 0L0 6L7 3z" fill="#E1FD09"/></marker></defs>
<text x="28" y="30" class="label-svg">视频系统</text><rect x="28" y="48" width="170" height="58" rx="12" class="box"/><text x="113" y="83" text-anchor="middle">Image Encoder</text><path d="M198 77H235" class="data-line"/><rect x="240" y="48" width="220" height="58" rx="12" class="box-current"/><text x="350" y="83" text-anchor="middle">四层 MA · L0 / L1 / L2 / L3</text><path d="M460 77H497" class="data-line"/><rect x="502" y="48" width="160" height="58" rx="12" class="box"/><text x="582" y="83" text-anchor="middle">Mask Decoder</text><path d="M582 106V145H290V185" class="control-line"/><rect x="200" y="185" width="180" height="54" rx="12" class="box"/><text x="290" y="218" text-anchor="middle">Memory Encoder</text>
<rect x="735" y="22" width="628" height="304" rx="18" fill="#202020" stroke="#3a3a3a"/><text x="760" y="52" class="label-svg">单层真实 Tensor 数据流</text>
<rect x="760" y="78" width="150" height="54" rx="10" class="box"/><text x="835" y="110" text-anchor="middle">当前 X · 4096</text><path d="M910 105H952" class="data-line"/><rect x="957" y="70" width="172" height="70" rx="10" class="box-current"/><text x="1043" y="98" text-anchor="middle">Self · Q50-R1</text><text x="1043" y="120" text-anchor="middle" class="small-svg muted-svg">2048 Q × 4096 K/V</text><path d="M1129 105H1180" class="data-line"/><rect x="1185" y="78" width="150" height="54" rx="10" class="box"/><text x="1260" y="110" text-anchor="middle">恢复 4096 更新</text>
<rect x="760" y="178" width="180" height="72" rx="10" class="box"/><text x="850" y="205" text-anchor="middle">F0 / 历史 / recent</text><text x="850" y="229" text-anchor="middle" class="small-svg muted-svg">4096 + 1020 + 4096 + 28</text><path d="M940 214H970" class="data-line"/><rect x="975" y="170" width="172" height="88" rx="10" class="box-current"/><text x="1061" y="198" text-anchor="middle">Cross · SCMA</text><text x="1061" y="220" text-anchor="middle" class="small-svg muted-svg">S64仅评分 · Top128</text><text x="1061" y="242" text-anchor="middle" class="small-svg muted-svg">9240 → 7192 Key</text><path d="M1147 214H1180" class="data-line"/><rect x="1185" y="178" width="150" height="72" rx="10" class="box"/><text x="1260" y="207" text-anchor="middle">完整 4096 Q</text><text x="1260" y="231" text-anchor="middle" class="small-svg muted-svg">Cross → FFN</text><path d="M1260 132V170" class="data-line"/></svg></div>
<div class="grid cols-4 model-facts"><div class="card flat"><h3>Self 输入</h3><p class="body-text">完整 Q/K/V 投影与 RoPE</p></div><div class="card flat"><h3>Self 计算</h3><p class="body-text acid">只减少 Query 行</p></div><div class="card flat"><h3>Cross 输入</h3><p class="body-text">条件 K/V 4096→2048</p></div><div class="card flat"><h3>Cross 计算</h3><p class="body-text acid">4096 Q 保持不变</p></div></div>{scope('P1 + RCR08 · F7起四层在线执行','未改变首帧提示、SMR或后续真实因果反馈')}</section>'''

cat=f'''<section class="slide" id="slide-02" data-source="CAT00 / CAT00V · Val30 / 61对象 / 14,228事件" data-notes="先把一个节点定义为4×4 Token块，再看4和8连通。真实集合通常聚集但存在破碎反例。时间稳定高于层间稳定，所以后续才研究跨帧复用。">{head(2,'CAT-00 · SPATIAL TOPOLOGY','条件 Block 具有空间聚集，但聚集不等于连续执行收益','统一定义空间分量、真实拓扑分布与时间/层间集合稳定性。','SCHEMATIC + MEASURED')}
<div class="grid" style="grid-template-columns:1fr 1.06fr;height:478px"><div class="card"><div class="card-title"><div><h2>64×64 Token → 16×16 Block</h2><p class="small">一个节点是4×4 Token块 · 同一选中集合的4/8连通</p></div><span class="tag">SCHEMATIC</span></div><div class="grid cols-2"><div><div class="block-grid selected">{''.join(f'<i class="{"on" if (r,c) in {(2,2),(2,3),(3,3),(4,4),(5,4),(5,5),(8,9),(9,9),(9,10)} else ""}"></i>' for r in range(16) for c in range(16))}</div><div class="matrix-caption"><strong>选中 Block 网格</strong><p>亮边为 Top-128 集合的定义示意</p></div></div><div class="neighbor-def"><div class="note-box"><strong>4 连通</strong><br>N / S / E / W<br><span class="acid">对角不连接</span></div><div class="note-box"><strong>8 连通</strong><br>加入四个对角<br><span class="acid">允许共享顶点</span></div><div class="formula" style="font-size:15px">largest / 128<br><span class="sub">最大分量占比 ≠ Attention Mass</span></div></div></div></div>
<div class="card"><div class="card-title"><div><h2>真实拓扑分布与集合继承</h2><p class="small">CAT00 · P0 · 14,228事件 · 30视频61对象</p></div><span class="tag">MEASURED</span></div><div id="catTopoChart" class="chart" style="height:245px"></div><div class="grid cols-3"><div class="kpi"><div class="kpi-label">最大分量占比</div><div class="headline-number acid">.794</div></div><div class="kpi"><div class="kpi-label">时间 Jaccard</div><div class="headline-number">.878</div></div><div class="kpi"><div class="kpi-label">层间 Jaccard</div><div class="headline-number">.612</div></div></div></div></div>{insights('4连通平均8.49个分量；最大分量平均占79.4%。','几何上存在机会，也有明显碎片化反例。','继续用同输入执行对照检验，而不是由拓扑直接推断加速。')}{scope('CAT00 / CAT00V · 频率与分量不是Attention权重','连通定义图为示意；右侧为真实固定事件统计')}</section>'''

kvr=f'''<section class="slide" id="slide-04" data-source="KVR01.1 · 六视频PC Replay" data-notes="KVR缓存的是条件Bank经过Projection后的K或V，不是旧Attention输出。R1只缓存完整K，跨F7到F9复用，V仍按当前选择计算。平均收益约2%，最终R没有启用。">{head(4,'KVR-01 · CROSS-FRAME PROJECTION REUSE','跨帧复用的是条件投影，不是旧 Attention 结果','固定条件内容和层权重使 K/V 可复用；当前 Query、选择集合与动态历史仍逐帧变化。','SCHEMATIC + MEASURED')}
<div class="grid" style="grid-template-columns:1.45fr .7fr;height:490px"><div class="card"><div class="card-title"><div><h2>R0 重复投影 → R1 跨帧读取完整 K</h2><p class="small">F0条件Bank不变 · F7/F8/F9当前帧独立因果执行</p></div><span class="tag">KVR-R1</span></div><svg class="svg-diagram" viewBox="0 0 820 245"><defs><marker id="kvrarr" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0 0L0 6L7 3z" fill="#E1FD09"/></marker></defs><rect x="20" y="25" width="140" height="65" rx="12" class="box"/><text x="90" y="52" text-anchor="middle">F0 条件Bank</text><text x="90" y="75" text-anchor="middle" class="small-svg muted-svg">4096 Tokens</text><path d="M160 57H205" class="data-line"/><rect x="210" y="25" width="175" height="65" rx="12" class="box-current"/><text x="297" y="52" text-anchor="middle">K Projection + RoPE</text><text x="297" y="75" text-anchor="middle" class="small-svg muted-svg">初始化执行一次</text><path d="M385 57H430" class="control-line"/><rect x="435" y="25" width="150" height="65" rx="12" class="box-current"/><text x="510" y="60" text-anchor="middle">完整 K cache</text><text x="510" y="80" text-anchor="middle" class="small-svg muted-svg">四层16 MiB</text>
<rect x="625" y="12" width="170" height="55" rx="10" class="box"/><text x="710" y="45" text-anchor="middle">F7 · 选择 / Gather</text><rect x="625" y="82" width="170" height="55" rx="10" class="box"/><text x="710" y="115" text-anchor="middle">F8 · 选择 / Gather</text><rect x="625" y="152" width="170" height="55" rx="10" class="box"/><text x="710" y="185" text-anchor="middle">F9 · 选择 / Gather</text><path d="M585 57H615V39H625" class="control-line"/><path d="M510 90V109H625" class="control-line"/><path d="M510 90V179H625" class="control-line"/><text x="35" y="150" class="label-svg">每帧仍重新计算</text><text x="35" y="180" class="small-svg muted-svg">当前 Q · SMR IDs · 选后 V · 动态Memory</text><text x="35" y="215" class="small-svg muted-svg">失效：条件版本 / 层 / 权重 / 位置变化</text></svg>
<table class="table compact"><thead><tr><th>策略</th><th>完整K缓存</th><th>完整V缓存</th><th>四层容量</th></tr></thead><tbody><tr><td>R0</td><td>否</td><td>否</td><td class="r">0 MiB</td></tr><tr class="current"><td>R1</td><td>是</td><td>否</td><td class="r">16 MiB</td></tr><tr><td>R2</td><td>否</td><td>是</td><td class="r">16 MiB</td></tr><tr><td>R3</td><td>是</td><td>是</td><td class="r">32 MiB</td></tr><tr><td>R4</td><td>是</td><td>lazy valid bits</td><td class="r">32.015625 MiB</td></tr></tbody></table></div>
<div><div class="card positive-kpi"><div class="kpi-label">六视频 R1 平均节省</div><div class="kpi-value acid">1.963%</div><div class="kpi-note">15 / 18 正向轮 · PC Replay</div></div><div class="card flat" style="margin-top:16px"><h3>为什么不能只看命中率</h3><p class="body-text">bike-packing 命中率最高却退化；drift-straight 命中率最低却收益最大。</p><div class="divider"></div><p class="small">缓存读取、格式转换、Packing与跨图复制仍产生真实成本。</p></div><div class="note-box warning" style="margin-top:16px"><strong>最终决策：</strong>RCR08 的 R 未启用 KVR；约2%均值不能替代稳定净收益。</div></div></div>{insights('只缓存K的R1最稳定，但平均收益约2%。','复用成立不代表缓存路径总成本更低。','保留机制证据，最终真机候选不叠加KVR。')}{scope('KVR01.1 · PC Replay · 非最终Mate80 R收益','KVR-R1与Q50-R1恢复方法无关')}</section>'''

video=f'''<section class="slide video-slide" id="slide-07" data-source="RCR08 · 418帧 / 6独立视频 + 1合集" data-notes="选择六个序列中的任意一个，拖动帧条观察同帧RGB、GT和四种方法。E只有三个视频，其余显示DEFERRED。可跳转F7或最差帧，点击图片放大，也可独立播放视频。">{head(7,'REAL VIDEO · SYNCHRONIZED FRAME COMPARISON','真实视频分割效果：同一帧观察四种方法','六个真实视频同步比较 RGB、GT 与 E / S / Q / R；逐帧指标与图像联动。','MEASURED · INTERACTIVE')}
<div class="video-controls card"><div class="controls"><select id="videoSelect" class="select"></select><button id="prevFrame" class="tool">←</button><b id="frameLabel">F007</b><button id="nextFrame" class="tool">→</button><button id="jumpF7" class="tool">F7</button><button id="jumpWorst" class="tool">最差帧</button></div><div class="controls"><button id="playSequence" class="tool acid-tool">播放当前视频</button><button id="playCombined" class="tool">播放合集</button></div></div>
<div class="image-stage video-stage"><img id="frameImage" alt="RGB、GT与四种方法同帧真实预测"/></div><input id="frameSlider" type="range" min="0" max="59" value="7"/><div id="frameMetrics" class="video-metrics"></div>{scope('RCR08固定媒体 · F7起干预 · 10fps仅离线播放速度','公开版不含私有媒体；本地版内嵌418帧与7段视频')}</section>'''

# Reuse the three actual style-sample pages without redesign.
cat_result=slides[0]; recon=slides[1]; final=slides[2]
for el,new_id,n in [(cat_result,'slide-03',3),(recon,'slide-05',5),(final,'slide-06',6)]:
    el['id']=new_id; el['class']=['slide']; el.select_one('.eyebrow').string=f'{n:02d} · '+el.select_one('.eyebrow').get_text().split('·',1)[1].strip()

main=soup.select_one('#slides'); main.clear()
for html in [model,cat,str(cat_result),kvr,str(recon),str(final),video]:
    main.append(BeautifulSoup(html,'html.parser'))
nav=soup.select_one('.nav'); nav.clear()
for i,label in enumerate(['模型位置','CAT','KVR','二维恢复','真机结果','真实视频']):
    b=soup.new_tag('button'); b['data-go']=str(i if i<3 else i); b.string=label
    if i==0:b['class']='active'
    nav.append(b)
# Direct chapter destinations after splitting CAT.
for b,dest in zip(nav.select('button'),[0,1,3,4,5,6]):b['data-go']=str(dest)
soup.select_one('.footer .offline-badge').string='OFFLINE · VISUAL CALIBRATION'
soup.title.string='EfficientSAM2 · 视觉校准样稿'
extra=soup.new_tag('style'); extra.string='''
.model-card{height:395px}.model-card .svg-diagram{height:290px}.model-facts{margin-top:14px}.model-facts .card{padding:14px 17px}.neighbor-def{display:grid;gap:12px;align-content:center}.foot-insights{margin-top:12px}#slide-04 .card>.svg-diagram{height:220px}#slide-05 .mini-result{height:205px}#slide-05 .mini-result .chart{height:125px}#slide-06 #finalChart{height:267px!important}.video-controls{display:flex;justify-content:space-between;align-items:center;padding:10px 14px;margin-bottom:10px}.video-stage{height:430px;display:flex;align-items:center;justify-content:center}.video-stage img{max-height:410px;width:auto;max-width:100%;object-fit:contain}.video-slide input[type=range]{width:100%;accent-color:#E1FD09;margin-top:10px}.video-metrics{font-size:12px;color:#bbb;display:flex;gap:22px;justify-content:center;margin-top:7px;min-height:20px}.video-metrics b{color:#E1FD09}.tool{background:#1b1b1b}.kpi{padding:8px}.kpi .headline-number{font-size:38px}.model-facts h3{color:#A0A0A0;font-size:13px;margin-bottom:7px}.model-facts p{margin:0;font-size:15px}.video-slide .section-head{margin-bottom:10px}
'''
soup.head.append(extra)
# Remove sample application; preserve the original ECharts payload and shell.
scripts=soup.find_all('script'); scripts[-1].decompose()
for placeholder in ['/*__REPORT_DATA__*/','/*__ASSET_SLOTS__*/','/*__APP_SCRIPT__*/']:
    sc=soup.new_tag('script'); sc.string=placeholder; soup.body.append(sc)
work=str(soup).replace('<script>/*__ASSET_SLOTS__*/</script>','/*__ASSET_SLOTS__*/')
(OUT/'report.v4.work.html').write_text(work,encoding='utf-8')
print(OUT/'report.v4.work.html')
