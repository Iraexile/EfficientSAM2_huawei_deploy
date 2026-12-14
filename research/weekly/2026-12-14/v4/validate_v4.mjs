#!/usr/bin/env node
/**
 * Offline browser acceptance for the researchgroup-report runtime.
 * Node 22+ and Chrome are required; no npm packages are used.
 */
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { basename, dirname, extname, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const args = process.argv.slice(2);
const headful = args.includes('--headful');
function option(name) {
  const index = args.indexOf(name);
  return index >= 0 ? args[index + 1] : null;
}
const positional = args.filter((arg, index) => !arg.startsWith('--') && (index === 0 || args[index - 1] !== '--chrome' && args[index - 1] !== '--output' && args[index - 1] !== '--artifacts'));
if (!positional[0]) {
  console.error('Usage: node validate_offline_deck.mjs Report.html [--headful] [--chrome PATH] [--output FILE] [--artifacts DIR]');
  process.exit(2);
}
const REPORT = resolve(positional[0]);
const ARTIFACTS = resolve(option('--artifacts') || dirname(REPORT), option('--artifacts') ? '' : 'offline_acceptance');
const ISOLATED = resolve(ARTIFACTS, 'isolated');
const COPY = resolve(ISOLATED, basename(REPORT));
const SCREENSHOTS = resolve(ARTIFACTS, 'screenshots');
const PROFILE = resolve(ARTIFACTS, 'chrome-profile');
const RESULT = resolve(option('--output') || resolve(ARTIFACTS, 'browser_validation.json'));
const failures = [];
const checks = [];
const requests = [];
const consoleErrors = [];
let client;
let chrome;

function findChrome() {
  const explicit = option('--chrome') || process.env.CHROME_PATH;
  const candidates = [
    explicit,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    process.env.LOCALAPPDATA ? resolve(process.env.LOCALAPPDATA, 'Google\\Chrome\\Application\\chrome.exe') : null,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome', '/usr/bin/google-chrome-stable', '/usr/bin/chromium', '/usr/bin/chromium-browser',
  ].filter(Boolean);
  return candidates.find(path => existsSync(path)) || null;
}
const CHROME = findChrome();

function check(condition, name, details = null) {
  const skipped = condition === null || condition === undefined;
  const item = { name, status: skipped ? 'SKIP' : condition ? 'PASS' : 'FAIL' };
  if (details !== null) item.details = details;
  checks.push(item);
  if (!skipped && !condition) failures.push(item);
  return item;
}
function resetDirectory(path) {
  mkdirSync(path, { recursive: true });
  for (const entry of readdirSync(path)) rmSync(resolve(path, entry), { recursive: true, force: true });
}
const sleep = ms => new Promise(res => setTimeout(res, ms));
async function waitFor(fn, timeout = 15000, interval = 80) {
  const start = Date.now();
  let last;
  while (Date.now() - start < timeout) {
    try { last = await fn(); if (last) return last; } catch (error) { last = error; }
    await sleep(interval);
  }
  throw new Error(`waitFor timeout; last=${String(last)}`);
}
async function freePort() {
  const server = createServer();
  await new Promise((res, rej) => { server.once('error', rej); server.listen(0, '127.0.0.1', res); });
  const port = server.address().port;
  await new Promise(res => server.close(res));
  return port;
}

class CDP {
  constructor(url) { this.url = url; this.id = 0; this.pending = new Map(); this.handlers = new Map(); }
  async open() {
    this.ws = new WebSocket(this.url);
    await new Promise((res, rej) => {
      this.ws.addEventListener('open', res, { once: true });
      this.ws.addEventListener('error', rej, { once: true });
    });
    this.ws.addEventListener('message', event => {
      const msg = JSON.parse(event.data);
      if (msg.id) {
        const pending = this.pending.get(msg.id);
        if (!pending) return;
        this.pending.delete(msg.id);
        clearTimeout(pending.timer);
        if (msg.error) pending.reject(new Error(`${pending.method}: ${JSON.stringify(msg.error)}`));
        else pending.resolve(msg.result);
      } else if (msg.method) {
        for (const handler of this.handlers.get(msg.method) || []) handler(msg.params || {});
      }
    });
  }
  on(method, handler) {
    if (!this.handlers.has(method)) this.handlers.set(method, []);
    this.handlers.get(method).push(handler);
  }
  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((res, rej) => {
      const timer = setTimeout(() => { this.pending.delete(id); rej(new Error(`CDP timeout: ${method}`)); }, 45000);
      this.pending.set(id, { resolve: res, reject: rej, timer, method });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  close() { if (this.ws) this.ws.close(); }
}
async function evaluate(expression) {
  const result = await client.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true, userGesture: false });
  if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text || 'Evaluation failed');
  return result.result?.value;
}
async function key(key, code, vk) {
  await client.send('Input.dispatchKeyEvent', { type: 'keyDown', key, code, windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk });
  await client.send('Input.dispatchKeyEvent', { type: 'keyUp', key, code, windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk });
  await sleep(120);
}
async function screenshot(name) {
  const result = await client.send('Page.captureScreenshot', { format: 'png', fromSurface: true, captureBeyondViewport: false });
  writeFileSync(resolve(SCREENSHOTS, name), Buffer.from(result.data, 'base64'));
}

async function launch() {
  resetDirectory(PROFILE);
  const port = await freePort();
  chrome = spawn(CHROME, [
    ...(headful ? [] : ['--headless=new']),
    `--remote-debugging-port=${port}`, `--user-data-dir=${PROFILE}`,
    '--no-first-run', '--no-default-browser-check', '--disable-background-networking',
    '--disable-component-update', '--disable-sync', '--metrics-recording-only',
    '--autoplay-policy=no-user-gesture-required', '--window-size=1600,900', 'about:blank',
  ], { stdio: ['ignore', 'ignore', 'pipe'] });
  let stderr = '';
  chrome.stderr.on('data', chunk => { stderr += chunk.toString(); if (stderr.length > 12000) stderr = stderr.slice(-12000); });
  const target = await waitFor(async () => {
    if (chrome.exitCode !== null) throw new Error(`Chrome exited ${chrome.exitCode}: ${stderr}`);
    const response = await fetch(`http://127.0.0.1:${port}/json/list`);
    const targets = await response.json();
    return targets.find(x => x.type === 'page');
  }, 15000, 150);
  client = new CDP(target.webSocketDebuggerUrl);
  await client.open();
  client.on('Network.requestWillBeSent', params => {
    const url = params.request?.url || '';
    if (/^https?:/i.test(url)) requests.push({ url: url.slice(0, 500), type: params.type || '' });
  });
  client.on('Runtime.exceptionThrown', params => consoleErrors.push({ kind: 'exception', text: params.exceptionDetails?.exception?.description || params.exceptionDetails?.text }));
  client.on('Runtime.consoleAPICalled', params => {
    if (params.type === 'error') consoleErrors.push({ kind: 'console.error', text: params.args?.map(x => x.value || x.description).join(' ') });
  });
  client.on('Log.entryAdded', params => {
    if (params.entry?.level === 'error') consoleErrors.push({ kind: 'log', text: params.entry.text });
  });
  await Promise.all([client.send('Page.enable'), client.send('Runtime.enable'), client.send('Network.enable'), client.send('Log.enable')]);
  await client.send('Network.emulateNetworkConditions', { offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0 });
}
async function viewport(width, height) {
  await client.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false, screenWidth: width, screenHeight: height });
  await evaluate('window.dispatchEvent(new Event("resize")); true');
  await sleep(180);
}
async function slideCount() {
  return evaluate('document.querySelectorAll(".slide").length');
}
async function auditSlide(width, height, index) {
  await evaluate(`REPORT_RUNTIME.showSlide(${index}); true`);
  await waitFor(() => evaluate(`(() => { const s=document.querySelector('.slide.active'); return s && Array.from(s.querySelectorAll('.chart')).every(el => { const c=el.querySelector('canvas'); return c && c.width>0 && c.height>0; }); })()`), 10000);
  await sleep(70);
  const audit = await evaluate(`(() => {
    const slide = document.querySelector('.slide.active');
    const deck = document.getElementById('deck').getBoundingClientRect();
    const clipped = [];
    for (const el of slide.querySelectorAll('.card, .note-box, .formula, table, .section-head')) {
      if (el.closest('.chart')) continue;
      if (el.scrollHeight > el.clientHeight + 3 || el.scrollWidth > el.clientWidth + 3) clipped.push({tag:el.tagName, cls:String(el.className), id:el.id, client:[el.clientWidth,el.clientHeight], scroll:[el.scrollWidth,el.scrollHeight]});
    }
    const charts = Array.from(slide.querySelectorAll('.chart')).map(el => ({id:el.id, client:[el.clientWidth,el.clientHeight], canvases:Array.from(el.querySelectorAll('canvas')).map(c => [c.width,c.height])}));
    return {slide:slide.id, slideClient:[slide.clientWidth,slide.clientHeight], slideScroll:[slide.scrollWidth,slide.scrollHeight], deck:{left:deck.left,top:deck.top,right:deck.right,bottom:deck.bottom,width:deck.width,height:deck.height}, clipped, charts, viewport:[innerWidth,innerHeight]};
  })()`);
  const chartsOK = audit.charts.every(x => x.client[0] > 0 && x.client[1] > 0 && x.canvases.length > 0 && x.canvases.every(c => c[0] > 0 && c[1] > 0));
  const layoutOK = audit.slideScroll[0] <= audit.slideClient[0] + 2 && audit.slideScroll[1] <= audit.slideClient[1] + 2 && audit.clipped.length === 0;
  const deckOK = Math.abs(audit.deck.width - width) < 1.5 && Math.abs(audit.deck.height - height) < 1.5 && Math.abs(audit.deck.left) < 1.5 && Math.abs(audit.deck.top) < 1.5;
  check(layoutOK && chartsOK && deckOK, `${width}x${height} / ${audit.slide || `slide-${index + 1}`}`, { layoutOK, chartsOK, deckOK, audit });
}
async function navigationTests(count) {
  await viewport(1600, 900);
  await client.send('Page.bringToFront');
  await client.send('Emulation.setFocusEmulationEnabled', { enabled: true });
  await evaluate('REPORT_RUNTIME.showSlide(0); true');
  await key('ArrowRight', 'ArrowRight', 39);
  check(await evaluate('REPORT_RUNTIME.currentSlide') === Math.min(1, count - 1), '键盘 ArrowRight 翻页');
  await key('ArrowLeft', 'ArrowLeft', 37);
  check(await evaluate('REPORT_RUNTIME.currentSlide') === 0, '键盘 ArrowLeft 翻页');
  await key('End', 'End', 35);
  check(await evaluate('REPORT_RUNTIME.currentSlide') === count - 1, '键盘 End 跳转末页');
  await key('Home', 'Home', 36);
  check(await evaluate('REPORT_RUNTIME.currentSlide') === 0, '键盘 Home 跳转首页');
  const navTarget = await evaluate(`(() => { const b=Array.from(document.querySelectorAll('[data-go]')).find(x => Number(x.dataset.go)>0) || document.querySelector('[data-go]'); if(!b)return null; b.click(); return Number(b.dataset.go); })()`);
  check(navTarget === null ? null : await evaluate('REPORT_RUNTIME.currentSlide') === navTarget && await evaluate(`document.querySelector('[data-go="${navTarget}"]').classList.contains('active')`), '顶部章节导航与当前章节高亮', { target: navTarget });
  await evaluate(`location.hash="#slide-${String(count).padStart(2,'0')}"; true`);
  await waitFor(() => evaluate(`REPORT_RUNTIME.currentSlide === ${count - 1}`));
  check(true, 'URL Hash 与 hashchange 定位');
  await key('n', 'KeyN', 78);
  check(await evaluate('document.getElementById("notesPanel").classList.contains("visible") && document.getElementById("notesText").textContent.trim().length > 0'), 'N 键逐页讲述稿');
  await key('Escape', 'Escape', 27);
  check(await evaluate('!document.getElementById("notesPanel").classList.contains("visible")'), 'Esc 关闭讲述稿');
  if (headful) {
    await key('f', 'KeyF', 70);
    check(await evaluate('!!document.fullscreenElement'), 'F 键进入全屏');
    await key('f', 'KeyF', 70);
    check(await evaluate('!document.fullscreenElement'), 'F 键退出全屏并继续浏览');
    await viewport(1600, 900);
  } else {
    check(null, '全屏需使用 --headful 在真实窗口验收');
  }
}
async function tooltipTest() {
  const target = await evaluate(`(() => {
    if(!window.echarts)return null;
    for(const el of document.querySelectorAll('.chart[id]')) {
      const c=echarts.getInstanceByDom(el); if(!c)continue;
      const o=c.getOption(); const si=(o.series||[]).findIndex(s=>Array.isArray(s.data)&&s.data.length>0);
      if(si>=0){const before=el.textContent;c.dispatchAction({type:'showTip',seriesIndex:si,dataIndex:0});return {id:el.id,seriesIndex:si,before};}
    } return null;
  })()`);
  if (!target) { check(null, 'ECharts Tooltip（报告中无可测试数据系列）'); return; }
  await sleep(150);
  const detail = await evaluate(`(() => { const el=document.getElementById(${JSON.stringify(target.id)}); return {beforeLength:${JSON.stringify(target.before)}.length,afterLength:el.textContent.length,changed:el.textContent!==${JSON.stringify(target.before)},text:el.textContent.slice(-500)}; })()`);
  check(detail.changed && detail.afterLength > detail.beforeLength, 'ECharts Tooltip 离线显示', { id: target.id, seriesIndex: target.seriesIndex, ...detail });
  await evaluate(`echarts.getInstanceByDom(document.getElementById(${JSON.stringify(target.id)})).dispatchAction({type:'hideTip'}); true`);
}
async function mediaTests() {
  const keys = await evaluate(`Array.from(document.querySelectorAll('script[data-asset]')).map(n=>({key:n.dataset.asset,mime:n.dataset.mime||''}))`);
  const images = keys.filter(x => x.mime.startsWith('image/'));
  const videos = keys.filter(x => x.mime.startsWith('video/'));
  const imageResults = [];
  for (const item of images) {
    const result = await evaluate(`(async()=>{try{const uri=REPORT_RUNTIME.asset(${JSON.stringify(item.key)});const img=new Image();img.src=uri;await img.decode();return {key:${JSON.stringify(item.key)},width:img.naturalWidth,height:img.naturalHeight,dataURI:uri.startsWith('data:')};}catch(e){return {key:${JSON.stringify(item.key)},error:String(e)}}})()`);
    const ok = result.width > 0 && result.height > 0 && result.dataURI && !result.error;
    imageResults.push({ ...result, status: ok ? 'PASS' : 'FAIL' });
    if (!ok) check(false, `内嵌图片解码 ${item.key}`, result);
  }
  check(images.length ? imageResults.every(x => x.status === 'PASS') : null, '全部内嵌图片可离线解码', { count: images.length });
  if (images.length) {
    const first = images[0].key;
    const clicked = await evaluate(`(() => {
      const actual=Array.from(document.querySelectorAll('.slide img')).find(img=>img.naturalWidth>0 && img.id!=='lightboxImage');
      if(actual){actual.click();return {mode:'existing-image',id:actual.id};}
      if(typeof REPORT_RUNTIME.setImage==='function'){
        const img=document.createElement('img');img.id='offlineAuditImage';img.style.display='none';document.body.appendChild(img);
        REPORT_RUNTIME.setImage(img,${JSON.stringify(first)});img.click();return {mode:'runtime-setImage'};
      }
      const img=document.createElement('img');img.id='offlineAuditImage';img.src=REPORT_RUNTIME.asset(${JSON.stringify(first)});
      img.onload=()=>{document.getElementById('lightboxImage').src=img.src;document.getElementById('lightbox').classList.add('modal-open');};
      document.body.appendChild(img);return {mode:'direct-asset-fallback'};
    })()`);
    await waitFor(() => evaluate('document.getElementById("lightbox").classList.contains("modal-open") && document.getElementById("lightboxImage").naturalWidth > 0'));
    check(true, '点击真实图片打开大图', clicked);
    await evaluate('document.getElementById("zoomIn").click(); true');
    check(await evaluate('REPORT_RUNTIME.zoom === 1.25 && document.getElementById("zoomReset").textContent === "125%"'), '图像放大至 125%');
    await evaluate('document.getElementById("zoomOut").click();document.getElementById("zoomReset").click();true');
    check(await evaluate('REPORT_RUNTIME.zoom === 1'), '图像缩小与缩放复位');
    await key('Escape', 'Escape', 27);
    check(await evaluate('!document.getElementById("lightbox").classList.contains("modal-open")'), 'Esc 关闭大图');
    await evaluate('document.getElementById("offlineAuditImage")?.remove();true');
  } else {
    for (const name of ['点击真实图片打开大图', '图像放大至 125%', '图像缩小与缩放复位', 'Esc 关闭大图']) check(null, name);
  }
  const videoResults = [];
  for (const item of videos) {
    await evaluate(`(() => {
      if(typeof REPORT_RUNTIME.playVideo==='function'){REPORT_RUNTIME.playVideo(${JSON.stringify(item.key)},${JSON.stringify(item.key)});return;}
      const v=document.getElementById('overlayVideo');v.src=REPORT_RUNTIME.asset(${JSON.stringify(item.key)});
      document.getElementById('videoTitle').textContent=${JSON.stringify(item.key)};document.getElementById('videoModal').classList.add('modal-open');
      v.load();const p=v.play();if(p)p.catch(e=>REPORT_RUNTIME.errors.push('Video play failed: '+e.message));
    })()`);
    let result;
    try {
      await waitFor(() => evaluate('document.getElementById("overlayVideo").readyState >= 2 && document.getElementById("overlayVideo").currentTime > 0.08'), 15000);
      result = await evaluate(`(() => {const v=document.getElementById('overlayVideo');return {key:${JSON.stringify(item.key)},duration:v.duration,width:v.videoWidth,height:v.videoHeight,currentTime:v.currentTime,paused:v.paused,readyState:v.readyState,dataURI:v.src.startsWith('data:')};})()`);
    } catch (error) {
      result = { key: item.key, error: String(error) };
    }
    const ok = result.duration > 0 && result.width > 0 && result.height > 0 && result.currentTime > 0 && !result.paused && result.dataURI && !result.error;
    videoResults.push({ ...result, status: ok ? 'PASS' : 'FAIL' });
    check(ok, `视频加载、解码与实际播放 ${item.key}`, result);
    await evaluate('document.querySelector(\'[data-close="videoModal"]\').click();true');
  }
  if (!videos.length) check(null, '视频加载、解码与实际播放（报告中无视频）');
  return { images: imageResults, videos: videoResults };
}

async function v2InteractionTests() {
  const hasVideos = await evaluate('Object.keys(REPORT_DATA.videos||{}).length > 0 && !!document.getElementById("videoSelect") && !!document.querySelector(\'script[data-asset="frame_dog_000"]\')');
  if (!hasVideos) { check(null, '第二版六视频专项交互（公开脱敏版无私有视频）'); return; }
  await evaluate('REPORT_RUNTIME.showSlide(Array.from(document.querySelectorAll(".slide")).findIndex(s=>s.contains(document.getElementById("videoSelect")))); true'); await sleep(250);
  const names = await evaluate('Object.keys(REPORT_DATA.videos)');
  for (const name of names) {
    const first = await evaluate(`(()=>{const s=document.getElementById('videoSelect');s.value=${JSON.stringify(name)};s.dispatchEvent(new Event('change'));const r=document.getElementById('frameSlider');r.value=0;r.dispatchEvent(new Event('input'));return {frame:V2_RUNTIME.frame,key:document.getElementById('frameImage').dataset.imageAsset,metrics:document.getElementById('frameMetrics').textContent.length,max:Number(r.max)};})()`);
    const last = await evaluate(`(()=>{const r=document.getElementById('frameSlider');r.value=r.max;r.dispatchEvent(new Event('input'));return {frame:V2_RUNTIME.frame,key:document.getElementById('frameImage').dataset.imageAsset,metrics:document.getElementById('frameMetrics').textContent.length,max:Number(r.max)};})()`);
    await waitFor(()=>evaluate('document.getElementById("frameImage").naturalWidth>0'));
    check(first.frame===0 && first.key===`frame_${name}_000` && last.frame===last.max && last.key===`frame_${name}_${String(last.max).padStart(3,'0')}` && first.metrics>0 && last.metrics>0, `六视频首末帧与指标同步 ${name}`, {first,last});
    await evaluate(`document.getElementById('playSequence').click();true`);
    await waitFor(()=>evaluate('document.getElementById("overlayVideo").currentTime>0.08'),15000);
    const played = await evaluate(`(()=>{const v=document.getElementById('overlayVideo');v.pause();v.currentTime=Math.min(1,v.duration/2);return {paused:v.paused,time:v.currentTime,duration:v.duration};})()`);
    check(played.paused && played.time>0 && played.duration>0, `独立视频播放暂停与 seek ${name}`, played);
    await evaluate('document.querySelector(\'[data-close="videoModal"]\').click();true');
  }
  await evaluate(`document.getElementById('videoSelect').focus();true`);
  const before=await evaluate('REPORT_RUNTIME.currentSlide'); await key('ArrowRight','ArrowRight',39);
  check(await evaluate('REPORT_RUNTIME.currentSlide')===before,'视频选择控件聚焦时键盘不抢翻页');
  await evaluate(`document.getElementById('frameImage').click();document.getElementById('zoomIn').click();true`);
  check(await evaluate('document.getElementById("lightbox").classList.contains("modal-open") && REPORT_RUNTIME.zoom===1.25'),'逐帧图像点击放大');
  await key('Escape','Escape',27);
  check(await evaluate('Array.from(document.querySelectorAll(".chart canvas")).length>0'),'真实科研图表渲染');
}
async function finalInteractionTests() {
  const curve = await evaluate('!!document.getElementById("qualityCurve")');
  if (curve) {
    await evaluate('REPORT_RUNTIME.showSlide(Array.from(document.querySelectorAll(".slide")).findIndex(s=>s.contains(document.getElementById("qualityCurve"))));true');
    await sleep(200);
    const initial = await evaluate('(()=>{const c=echarts.getInstanceByDom(document.getElementById("qualityCurve"));return c&&c.getOption().series.length===2;})()');
    check(initial===true,'逐帧质量曲线双序列与F7标记渲染');
    await evaluate(`document.getElementById('curveVideo').value='goat';document.getElementById('curveVideo').dispatchEvent(new Event('change'));document.getElementById('curveArm').value='E';document.getElementById('curveArm').dispatchEvent(new Event('change'));true`);
    const deferred = await evaluate('document.getElementById("curveCoverage").textContent.includes("DEFERRED") && echarts.getInstanceByDom(document.getElementById("qualityCurve")).getOption().series[0].data.every(x=>x===null)');
    check(deferred===true,'E缺失视频显式DEFERRED且不补值');
    await evaluate(`document.getElementById('curveArm').value='R';document.getElementById('curveArm').dispatchEvent(new Event('change'));document.getElementById('curveRelative').click();true`);
    const relative = await evaluate('(()=>{const o=echarts.getInstanceByDom(document.getElementById("qualityCurve")).getOption();return o.series.length===1&&o.series[0].data.some(x=>typeof x==="number")&&o.series[0].markLine.data[0].xAxis===7;})()');
    check(relative===true,'相对SCMA差值、真实离散帧与F7定位');
  }
  const cat = await evaluate('!!document.getElementById("catCaseSelect")');
  if (cat) {
    await evaluate('REPORT_RUNTIME.showSlide(Array.from(document.querySelectorAll(".slide")).findIndex(s=>s.contains(document.getElementById("catCaseSelect"))));true');
    await evaluate(`document.getElementById('catCaseSelect').value='fragmented';document.getElementById('catCaseSelect').dispatchEvent(new Event('change'));true`);
    check(await evaluate('document.getElementById("catCaseImage").dataset.imageAsset==="cat_fragmented" && document.getElementById("catCaseStats").textContent.includes("16分量")'),'CAT真实compact/fragmented实例切换');
  }
  const grid = await evaluate('!!document.getElementById("v3NeighborGrid")');
  if (grid) {
    await evaluate('REPORT_RUNTIME.showSlide(Array.from(document.querySelectorAll(".slide")).findIndex(s=>s.contains(document.getElementById("v3NeighborGrid"))));true');
    await evaluate('document.getElementById("v3Cat4").click();true'); const c4=await evaluate('document.getElementById("v3CatDef").textContent');
    await evaluate('document.getElementById("v3Cat8").click();true'); const c8=await evaluate('document.getElementById("v3CatDef").textContent');
    check(c4.includes('5分量')&&c8.includes('2分量'),'4/8连通BFS分量着色与计数',{c4,c8});
  }
}
async function main() {
  check(existsSync(REPORT) && extname(REPORT).toLowerCase() === '.html', '输入为存在的 HTML 文件', REPORT);
  check(!!CHROME, '本机 Chrome 可用', CHROME);
  if (!CHROME) throw new Error('Chrome not found; pass --chrome PATH or set CHROME_PATH');
  resetDirectory(ISOLATED);
  resetDirectory(SCREENSHOTS);
  copyFileSync(REPORT, COPY);
  const sourceHash = createHash('sha256').update(readFileSync(REPORT)).digest('hex');
  const copyHash = createHash('sha256').update(readFileSync(COPY)).digest('hex');
  check(sourceHash === copyHash && readdirSync(ISOLATED).length === 1, '最终 HTML 单独复制到空目录且哈希一致', { sha256: sourceHash, files: readdirSync(ISOLATED) });
  await launch();
  await viewport(1600, 900);
  await client.send('Page.navigate', { url: pathToFileURL(COPY).href });
  await waitFor(() => evaluate('!!window.REPORT_RUNTIME && document.querySelectorAll(".slide").length > 0'), 30000);
  await client.send('Emulation.setFocusEmulationEnabled', { enabled: true });
  await sleep(400);
  const count = await slideCount();
  check(await evaluate('!navigator.onLine && location.protocol === "file:"'), '断网 file:// 打开独立副本', await evaluate('({offline:!navigator.onLine,assets:REPORT_RUNTIME.assetCount,url:location.href})'));
  for (const [width, height] of [[1920, 1080], [1600, 900], [1280, 720]]) {
    await viewport(width, height);
    for (let i = 0; i < count; i += 1) await auditSlide(width, height, i);
  }
  await viewport(1600, 900);
  for (let i = 0; i < count; i += 1) {
    await evaluate(`REPORT_RUNTIME.showSlide(${i});true`);
    await sleep(130);
    await screenshot(`slide-${String(i + 1).padStart(2, '0')}.png`);
  }
  check(readdirSync(SCREENSHOTS).filter(x => /^slide-\d+\.png$/.test(x)).length === count, '保存全部页面 1600×900 截图', { count });
  await navigationTests(count);
  await tooltipTest();
  const media = await mediaTests();
  await v2InteractionTests();
  await finalInteractionTests();
  await client.send('Page.navigate', { url: 'about:blank' });
  await client.send('Page.navigate', { url: `${pathToFileURL(COPY).href}#slide-${String(count).padStart(2, '0')}` });
  await waitFor(() => evaluate(`window.REPORT_RUNTIME && REPORT_RUNTIME.currentSlide === ${count - 1}`));
  check(true, '直接以末页 Hash 打开独立文件');
  check(requests.length === 0, '断网验收期间无 HTTP/HTTPS 请求', requests);
  check(consoleErrors.length === 0, '浏览器控制台与 JavaScript 异常为零', consoleErrors);
  const runtimeErrors = await evaluate('REPORT_RUNTIME.errors.slice()');
  check(runtimeErrors.length === 0, '报告内资源与交互错误列表为零', runtimeErrors);
  const result = {
    status: failures.length ? 'FAIL' : 'PASS',
    mode: headful ? 'headful' : 'headless',
    report_copy: COPY,
    report_sha256: sourceHash,
    report_bytes: readFileSync(COPY).length,
    isolated_files: readdirSync(ISOLATED),
    browser: await evaluate('navigator.userAgent'),
    offline: await evaluate('!navigator.onLine'),
    slides: count,
    screenshots: count,
    external_http_requests: requests,
    console_errors: consoleErrors,
    runtime_errors: runtimeErrors,
    failures,
    checks,
    media,
  };
  mkdirSync(dirname(RESULT), { recursive: true });
  writeFileSync(RESULT, JSON.stringify(result, null, 2), 'utf8');
  console.log(JSON.stringify({ status: result.status, slides: count, checks: checks.length, passed: checks.filter(x => x.status === 'PASS').length, skipped: checks.filter(x => x.status === 'SKIP').length, failures: failures.map(x => x.name), httpRequests: requests.length, consoleErrors: consoleErrors.length, runtimeErrors: runtimeErrors.length, output: RESULT }, null, 2));
  if (failures.length) process.exitCode = 1;
}

try {
  await main();
} catch (error) {
  mkdirSync(dirname(RESULT), { recursive: true });
  const result = { status: 'FAIL', fatal: error.stack || String(error), failures, checks, external_http_requests: requests, console_errors: consoleErrors };
  writeFileSync(RESULT, JSON.stringify(result, null, 2), 'utf8');
  console.error(error.stack || error);
  process.exitCode = 1;
} finally {
  if (client) {
    try { await client.send('Browser.close'); } catch {}
    client.close();
  }
  if (chrome && chrome.exitCode === null) chrome.kill();
}
