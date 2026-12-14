from pathlib import Path
from bs4 import BeautifulSoup
import json,re,shutil
R=Path(__file__).resolve().parent
V3=R.parent/'v3'
base=BeautifulSoup((R/'report.v4.work.html').read_text(encoding='utf-8'),'html.parser')
cal=BeautifulSoup((R/'report.v4.work.html').read_text(encoding='utf-8'),'html.parser')
old=BeautifulSoup((V3/'report.public.work.html').read_text(encoding='utf-8'),'html.parser')
oldslides=old.select('.slide')

def section(n): return oldslides[n-1]
def calibration(n): return cal.select_one(f'#slide-{n:02d}')

def transform(s,number,appendix=False):
    s=BeautifulSoup(str(s),'html.parser').select_one('.slide')
    s['id']=f'slide-{number:02d}'
    s['class']=['slide']+(['appendix-slide'] if appendix else [])
    s['data-nav']='附录' if appendix else '主线'
    # Freeze the v4 gray/acid scientific palette.
    for a,b in {'#72A7FF':'#D8D8D8','#FFAD66':'#E1FD09','#B99CFF':'#8A8A8A','#8FE388':'#E1FD09','#FF8177':'#777777','#33465e':'#343434','#243449':'#2b2b2b','#24405f':'#363b19','#282018':'#363b19'}.items():
        for tag in s.find_all(True):
            for attr in ['fill','stroke','color']:
                if tag.get(attr)==a: tag[attr]=b
    for x in s.select('.main-svg'):
        x['class']=['svg-diagram','main-svg']
    head=s.select_one('.section-head')
    eb=head.select_one('.eyebrow')
    eb.string=f'{number:02d} · '+('TECHNICAL APPENDIX' if appendix else str(s.get('data-source','RESEARCH EVIDENCE')))
    tag=head.select_one('.tag'); tag['class']=['tag','acid-tag']
    lead=soup_newlead(s.get('data-notes',''))
    head.select_one('div').append(BeautifulSoup(f'<p class="lead">{lead}</p>','html.parser'))
    # Remove only the repeated module locator; the detailed operation remains in each figure.
    for x in s.select('.location-strip'): x.decompose()
    copy=s.select_one('.screen-copy')
    paragraphs=[p.get_text() for p in copy.select('.screen-text')] if copy else []
    if copy: copy.decompose()
    notes=s.get('data-notes','').split('。')
    decision=next((x.strip() for x in reversed(notes) if x.strip()),'保留固定证据边界')
    ins=BeautifulSoup(f'''<div class="grid cols-3 foot-insights"><div class="insight"><strong>实验设计</strong><p>{paragraphs[0] if paragraphs else '固定输入，仅改变本页所示操作。'}</p></div><div class="insight"><strong>观察 / 解释</strong><p>{paragraphs[1] if len(paragraphs)>1 else s.get('data-notes','')}</p></div><div class="insight focus"><strong>研究决策</strong><p>{decision}</p></div></div>''','html.parser')
    scope=s.select_one('.scope-line')
    if scope: scope.insert_before(ins)
    for sp in s.select('.split'):
        for child in sp.find_all(recursive=False):
            if child.name=='div': child['class']=list(child.get('class',[]))+['card','flat']
    if s.select_one('#v3Cat4'): s.select_one('#v3Cat4').string='4连通：5分量'
    if s.select_one('#v3Cat8'): s.select_one('#v3Cat8').string='8连通：2分量'
    return s

def soup_newlead(notes):
    text=notes.split('。')[0].strip()
    return (text[:95]+'…') if len(text)>95 else text

# New detailed tensor page required by the approved construction brief.
detail=BeautifulSoup('''<section class="slide" data-source="CFA00 / RCR02 / RCR08 · 单层真实张量边界" data-notes="当前帧Self先完整投影QKV并做RoPE，只Gather代表Query；矩形SDPA后仅一次OutProj，再恢复更新并加各自残差。Cross使用完整4096 Query，条件Bank压缩与动态Bank拼接，S64只负责评分。"><div class="section-head"><div><div class="eyebrow">TECHNICAL APPENDIX</div><h1>单层完整数据流：Self 减行，Cross 减列</h1><p class="lead">操作发生在投影之后与各自残差之前；Q50 不减少 Cross Query，KVR 不在最终实装路径。</p></div><span class="tag acid-tag">SCHEMATIC</span></div><div class="grid cols-2 detail-grid"><div class="card"><div class="card-title"><div><h2>当前帧 Self · 4096 → 2048 Q</h2><p class="small">X∈R^{4096×256} · 全量QKV / RoPE → A/D代表 → 矩形SDPA</p></div><span class="tag">Q50-R1</span></div><div class="arrow-flow vertical-flow"><span class="flow-node">完整 QKV + RoPE<br><small>Q/K/V = 4096×256</small></span><b>↓ 仅 Gather Q</b><span class="flow-node current">Qrep 2048×256 × K/V 4096×256<br><small>规则矩形 SDPA</small></span><b>↓ 一次 OutProj</b><span class="flow-node current">Urep → R1恢复 Û 4096×256<br><small>B/C = (UA+UD)/2</small></span><b>↓ 每个位置独立</b><span class="flow-node">Xi + Ûi · 原始 residual</span></div></div><div class="card"><div class="card-title"><div><h2>Memory Cross · 完整 4096 Q</h2><p class="small">条件Bank与动态Bank分别投影；紧凑Gather后进入Cross与FFN</p></div><span class="tag">SCMA / P1</span></div><div class="arrow-flow vertical-flow"><span class="flow-node">条件Bank 4096 + 动态Bank 5144<br><small>F0 / FIFO / recent / pointer</small></span><b>↓ 条件 S64 评分 · Top128 Block</b><span class="flow-node current">条件K/V 4096→2048<br><small>原RoPE坐标 · 紧凑Gather</small></span><b>↓ 拼接动态K/V</b><span class="flow-node current">4096 Q × 7192 K/V<br><small>Cross Attention → OutProj + residual</small></span><b>↓ 串行进入</b><span class="flow-node">FFN + residual → 下一层</span></div></div></div><div class="grid cols-3 foot-insights"><div class="insight"><strong>保留</strong><p>完整Self K/V、完整Cross Q、原残差及四层串行。</p></div><div class="insight"><strong>减少</strong><p>Self真实QK/PV行数与Cross条件K/V列数。</p></div><div class="insight focus"><strong>未实装</strong><p>CAT、KVR、TIR、CFA与自写Kernel均不进入R。</p></div></div><div class="scope-line"><span>张量形状为F7固定示例；pointer与动态尾随帧更新</span><span>结构与实测延迟分开标记</span></div></section>''','html.parser').select_one('.slide')

quality=BeautifulSoup('''<section class="slide appendix-slide" data-source="RCR08 · 六个完整因果视频逐帧真实CSV" data-notes="选择视频、指标与方案查看真实逐帧曲线，可切换绝对值与相对SCMA差值。F7以虚线标出，缺失E不插值不补齐。"><div class="section-head"><div><div class="eyebrow">TECHNICAL APPENDIX</div><h1>逐帧质量曲线：平均值之外的波动与退化</h1><p class="lead">原始离散帧指标，不做平滑插值；E 缺失序列显式保留 DEFERRED。</p></div><span class="tag acid-tag">EVALUATED · INTERACTIVE</span></div><div class="card quality-curve-card"><div class="controls quality-controls"><select id="curveVideo" class="select"></select><select id="curveMetric" class="select"><option value="JF">J&amp;F</option><option value="J">GT IoU (J)</option><option value="F">Boundary F</option></select><select id="curveArm" class="select"><option value="R">R</option><option value="Q">Q</option><option value="S">S</option><option value="E">E</option></select><div class="seg"><button id="curveAbsolute" class="active primary">绝对值</button><button id="curveRelative">相对 S 差值</button></div><span id="curveCoverage" class="tag"></span></div><div id="qualityCurve" class="chart" style="height:405px"></div></div><div class="grid cols-3 foot-insights"><div class="insight"><strong>绝对值</strong><p>同时绘制所选方案与SCMA，保留真实逐帧起伏。</p></div><div class="insight"><strong>相对值</strong><p>以SCMA为零点，显示所选方案的逐帧差。</p></div><div class="insight focus"><strong>边界</strong><p>E未覆盖的视频不参与补值；曲线不替代六视频等权汇总。</p></div></div><div class="scope-line"><span>F7为干预起点 · J/F/J&amp;F来自同一真实评价</span><span>切换只改变显示，不修改数据</span></div></section>''','html.parser').select_one('.slide')

# Main: 26 pages. Appendices: 12 pages, all navigable.
# Five-part evidence chain requested by the owner:
# spatial finding -> geometry/kernel limits -> Query reduction -> combined gain -> quality.
main=[
 section(1),section(3),section(4),section(8),calibration(3),section(13),
 section(14),section(15),section(16),section(28),section(24),section(19),section(20),section(21),section(22),
 section(25),section(26),section(27),section(29),calibration(5),section(32),section(33),calibration(6),section(36),calibration(7),section(38)
]
appendix=[section(2),detail,section(6),section(7),section(9),section(10),section(11),section(17),section(18),section(23),section(31),quality]
container=base.select_one('#slides');container.clear()
for i,s in enumerate(main+appendix,1):
    if s in [calibration(3),calibration(5),calibration(6),calibration(7)]:
        s=BeautifulSoup(str(s),'html.parser').select_one('.slide');s['id']=f'slide-{i:02d}';s['class']=['slide']+(['video-slide'] if s.select_one('#videoSelect') else [])
        eb=s.select_one('.eyebrow');eb.string=f'{i:02d} · '+eb.get_text().split('·',1)[-1].strip()
    else:s=transform(s,i,i>26)
    container.append(s)
nav=base.select_one('.nav');nav.clear()
for label,idx in [('总览',0),('空间发现',3),('复用与Kernel',6),('瓶颈定位',11),('Query减量',15),('联合真机',21),('质量与视频',23),('技术附录',26)]:
    b=base.new_tag('button');b['data-go']=str(idx);b.string=label;nav.append(b)
# Make the five headline results immediately visible without changing evidence.
for text in base.select('#slide-04 text'):
    if text.string=='.794': text.string='79.4%'
    if text.string=='.878': text.string='0.878'
for node in list(base.select_one('#slide-04').find_all(string=True)):
    if '.794' in node or '.878' in node:
        node.replace_with(node.replace('.794','79.4%').replace('.878','0.878'))
base.select_one('#slide-17 .lead').string='Q50 将 Query 4096→2048，核心 QK/PV 理论算量降低50%；K/V与完整更新保持不变。'
base.select_one('#slide-22 .lead').string='Self Query 4096→2048，核心 QK/PV 算量降低50%；Cross 保留完整 4096 Q。'
key_pattern=re.compile(r'79\.4%|0\.878|17\.91%|7\.37%|0\.060(?:156)?\s*pp|4096\s*→\s*2048|2048×4096|(?<![\d.])50%')
for slide_no in [4,17,20,22,23,24,26]:
    slide=base.select_one(f'#slide-{slide_no:02d}')
    for node in list(slide.find_all(string=key_pattern)):
        if node.parent.name in ['script','style'] or node.parent.find_parent('svg'): continue
        parts=[];rest=str(node)
        while rest:
            match=key_pattern.search(rest)
            if not match: parts.append(rest);break
            if match.start(): parts.append(rest[:match.start()])
            mark=base.new_tag('span');mark['class']=['key-data'];mark.string=match.group();parts.append(mark)
            rest=rest[match.end():]
        node.replace_with(*parts)
base.select_one('.offline-badge').string='OFFLINE · COMPLETE RESEARCH REPORT'
base.title.string='EfficientSAM2 · 本周科研完整汇报'
base.select_one('#pageIndicator').string='01 / 38'
extra=base.new_tag('style');extra.string='''
.nav button{padding:7px 9px;font-size:12px}.slide .section-head{margin-bottom:10px}.slide .section-head h1{font-size:34px}.slide .lead{font-size:16px;line-height:1.4;max-width:1200px}.main-svg{height:390px!important}.split{display:grid;grid-template-columns:1fr 1fr;gap:16px}.split.wide-left{grid-template-columns:3fr 2fr}.split>.card{padding:13px;height:455px}.split>.card .main-svg{height:385px!important}.slide>.main-svg{height:405px!important}.figure-caption{font-size:13px;color:var(--muted);text-align:center;line-height:1.4;margin:7px}.story-media{height:340px;width:100%;object-fit:contain}.media-img{max-width:100%;object-fit:contain}.media-pair{display:grid;gap:8px}.inline-controls{display:flex;gap:12px;justify-content:center;margin:6px}.inline-controls button,.controls button{background:#1b1b1b;color:#fff;border:1px solid #555;border-radius:9px;padding:7px 11px}.screen-copy{display:none}.slide .foot-insights{margin-top:8px}.slide .foot-insights p{font-size:12px}.slide .insight strong{font-size:12px}.slide .scope-line{bottom:12px}.formula{padding:8px;font-size:15px}.location-strip{display:none}.detail-grid{height:475px}.vertical-flow{flex-direction:column;align-items:stretch;text-align:center;gap:8px}.vertical-flow .flow-node{padding:9px;font-size:14px}.vertical-flow small{color:var(--muted)}.vertical-flow b{color:var(--acid);font-size:12px}.quality-curve-card{height:465px}.quality-curve-card #qualityCurve{height:385px!important}.quality-controls{justify-content:center;margin-bottom:8px}.neighbor-grid{display:grid;grid-template-columns:repeat(7,32px);gap:4px;justify-content:center;margin:75px auto 15px}.neighbor-grid i{width:32px;height:32px;background:#202020;border:1px solid #555;border-radius:4px}.neighbor-grid i.selected{background:#E1FD09}.frame-img{height:470px}.appendix-slide .section-head .lead{max-width:1100px}.video-controls{height:58px}.video-stage{height:425px}.video-slide .section-head{margin-bottom:8px}#catCaseSelect,#catConnectivity{margin:4px;padding:7px;background:#1b1b1b;color:#fff;border:1px solid #555;border-radius:8px}.video-lab{display:grid;grid-template-columns:1fr 350px;gap:16px}.controls select{margin:4px}.note-box{font-size:12px}.small-button{margin:5px;padding:8px}.video-button{background:#1b1b1b;color:#fff;border:1px solid #555;border-radius:8px}
.story-media{height:310px}.mini-result{height:205px}.mini-result .chart{height:125px}.mini-result .card{padding:13px 17px}#finalChart{height:260px!important}#slide-14 .split>.card .main-svg{height:170px!important}#slide-37 .split>.card{height:330px}#slide-37>.main-svg{height:240px!important}.quality-curve-card{height:450px}.quality-curve-card #qualityCurve{height:350px!important}
.key-data{color:var(--acid);font-weight:850;background:rgba(225,253,9,.12);border-bottom:2px solid var(--acid);border-radius:4px;padding:0 .18em;white-space:nowrap;box-decoration-break:clone;-webkit-box-decoration-break:clone}.big-number .key-data{font-size:inherit;background:none;padding:0;border:0}.headline-number.key-data{display:inline-block}.section-head h1 .key-data{background:none;padding:0}
'''
base.head.append(extra)
for sc in base.find_all('script'):
    if sc.string and sc.string.strip()=='/*__APP_SCRIPT__*/':sc.string='/*__APP_SCRIPT__*/'
(R/'report.v4final.work.html').write_text(str(base).replace('<script>/*__ASSET_SLOTS__*/</script>','/*__ASSET_SLOTS__*/'),encoding='utf-8')
print(json.dumps({'slides':len(base.select('.slide')),'main':len(main),'appendix':len(appendix)}))
