(()=>{
'use strict';
const $=id=>document.getElementById(id), has=k=>!!document.querySelector(`script[data-asset="${k}"]`);
const img=(id,key)=>{const e=$(id);if(e&&has(key))REPORT_RUNTIME.setImage(e,key)};
img('catDistribution','cat_distribution');img('cfaCounterexample','cfa_counterexample');
const cases={compact:{key:'cat_compact',text:'真实紧凑案例：四连通分量为 1。颜色仅表示选中 Block。'},fragmented:{key:'cat_fragmented',text:'真实破碎案例：16 个四连通分量，最大分量占比 0.203。'},temporal:{key:'cat_temporal',text:'真实相邻帧 Block ID 变化；用于观察时间集合差异。'},rowrun:{key:'cat_rowrun',text:'真实行连续段案例；Row-run 与连通分量不是同一指标。'}};
let mode4=true;
function updateCase(){const c=cases[$('catCaseSelect')?.value||'compact'];if(!c)return;img('catCaseImage',c.key);if($('catCaseStats'))$('catCaseStats').textContent=c.text+(mode4?' 当前按 4 连通解释；对角不连接。':' 当前按 8 连通解释；对角允许连接。')}
if($('catCaseSelect')){$('catCaseSelect').onchange=updateCase;$('catConnectivity').onclick=()=>{mode4=!mode4;$('catConnectivity').textContent=`切换：当前 ${mode4?4:8} 连通`;updateCase()};updateCase()}
const videos=REPORT_DATA.videos||{};
let currentVideo=Object.keys(videos)[0],currentFrame=7;
function updateFrame(){const v=videos[currentVideo];if(!v)return;currentFrame=Math.max(0,Math.min(v.frames-1,currentFrame));const key=`frame_${currentVideo}_${String(currentFrame).padStart(3,'0')}`;img('frameImage',key);$('frameSlider').max=String(v.frames-1);$('frameSlider').value=String(currentFrame);$('frameLabel').textContent=`F${String(currentFrame).padStart(3,'0')} / ${v.frames-1}`;const m=(v.metrics&&v.metrics[currentFrame])||{};$('frameMetrics').innerHTML=['S','Q','R','E'].filter(a=>m[a]).map(a=>`<b>${a}</b>　J ${(100*m[a].J).toFixed(3)}　F ${(100*m[a].F).toFixed(3)}　J&F ${(50*(m[a].J+m[a].F)).toFixed(3)}`).join('<br>')||'当前臂无公开指标';}
if($('videoSelect')){for(const name of Object.keys(videos)){const o=document.createElement('option');o.value=name;o.textContent=`${name} · ${videos[name].frames} 帧`;$('videoSelect').appendChild(o)}$('videoSelect').onchange=()=>{currentVideo=$('videoSelect').value;currentFrame=Math.min(7,videos[currentVideo].frames-1);updateFrame()};$('frameSlider').oninput=()=>{currentFrame=Number($('frameSlider').value);updateFrame()};$('prevFrame').onclick=()=>{currentFrame--;updateFrame()};$('nextFrame').onclick=()=>{currentFrame++;updateFrame()};$('playSequence').onclick=()=>REPORT_RUNTIME.playVideo(`video_${currentVideo}`,`${currentVideo} · 独立真实预测视频`);$('playCombined').onclick=()=>REPORT_RUNTIME.playVideo('video_combined','RCR08 · 六视频合集');updateFrame()}
window.V2_RUNTIME={updateFrame,updateCase,get video(){return currentVideo},get frame(){return currentFrame}};
})();
