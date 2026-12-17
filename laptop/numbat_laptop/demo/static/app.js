/* Numbat Mission Control: browser side. Plain JS, no build step. */
'use strict';

// ---------------------------------------------------------------------------------------------
// constants
// ---------------------------------------------------------------------------------------------
const PHASES = {
  scan_map: { label: 'Map scan', color: '#008a17' },
  drive_to_object: { label: 'Drive to object', color: '#257de0' },
  go_home: { label: 'Return home', color: '#257de0' },
  vla_pick: { label: 'VLA pick', color: '#f47230' },
  hand_pick: { label: 'Pick by hand', color: '#f47230' },
  secure_grip: { label: 'Secure grip', color: '#00b894' },
  carry_open: { label: 'Carry pose', color: '#00b894' },
  drive_to_box: { label: 'Drive to box', color: '#f2a600' },
  release: { label: 'Release', color: '#ee7fac' },
  idle: { label: 'Idle', color: '#CBD5E1' },
};
const LEGEND_PHASES = ['scan_map', 'drive_to_object', 'vla_pick', 'secure_grip', 'drive_to_box', 'release', 'idle'];
const CLS = { screwdriver: '#E8590C', glue_stick: '#7C3AED', eraser: '#DB2777', small_block: '#0891B2' };
const clsColor = (c) => CLS[c] || '#64748B';
const phase = (k) => PHASES[k] || { label: k || 'Other', color: '#94A3B8' };
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const nice = (c) => String(c || '').replace(/_/g, ' ');
const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);
const fmt = (v, d = 0) => (v === null || v === undefined || Number.isNaN(+v) ? '–' : (+v).toFixed(d));
const hms = (t) => new Date(t * 1000).toLocaleTimeString([], { hour12: false });
const dur = (s) => (s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`);

let S = null;            // latest server state
let TEL = [];            // telemetry samples (1 Hz)
let TAB = 'mission';
let lastRender = 0;

// ---------------------------------------------------------------------------------------------
// server comms
// ---------------------------------------------------------------------------------------------
async function api(path, body) {
  try {
    const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    const j = await r.json().catch(() => ({}));
    if (j && j.message) toast(j.message, j.ok === false);
    else if (!r.ok) toast(`Request failed (${r.status})`, true);
    return j;
  } catch (e) {
    toast(`Laptop server not reachable: ${e}`, true);
    return { ok: false };
  }
}
let toastT = 0;
function toast(msg, err) {
  const t = $('toast');
  t.textContent = msg;
  t.className = 'toast show' + (err ? ' err' : '');
  clearTimeout(toastT);
  toastT = setTimeout(() => { t.className = 'toast' + (err ? ' err' : ''); }, err ? 5000 : 2600);
}

function connect() {
  const es = new EventSource('/events');
  es.addEventListener('full', (e) => { const d = JSON.parse(e.data); TEL = d.telemetry || []; S = d; schedule(); });
  es.onmessage = (e) => {
    const d = JSON.parse(e.data);
    if (d.telemetry && d.telemetry.length) {
      const last = TEL.length ? TEL[TEL.length - 1].t : 0;
      for (const s of d.telemetry) if (s.t > last) TEL.push(s);
      if (TEL.length > 3700) TEL.splice(0, TEL.length - 3600);
    }
    S = d;
    schedule();
  };
  es.onerror = () => { $('health').innerHTML = '<span><i class="dot bad"></i>Laptop server offline: reconnecting…</span>'; };
}
let rafPending = false;
function schedule() {
  if (rafPending) return;
  rafPending = true;
  requestAnimationFrame(() => { rafPending = false; render(); });
}

// ---------------------------------------------------------------------------------------------
// helpers on state
// ---------------------------------------------------------------------------------------------
const nav = () => (S && S.robot.nav.data) || {};
const vla = () => (S && S.robot.vla.data) || {};
const agent = () => (S && S.robot.agent.data) || {};
const ctl = () => (S && S.ctl) || {};
const mission = () => ctl().mission;
const running = () => mission() && mission().state === 'running';
const autoRun = () => running() && mission().mode === 'auto';
const lastTel = () => (TEL.length ? TEL[TEL.length - 1] : {});
function currentStep() {
  const m = mission();
  if (!m || !m.current_step) return null;
  for (const it of m.items) for (const st of it.steps) if (st.id === m.current_step) return { item: it, step: st };
  return null;
}
function phaseNow() { return (lastTel().phase) || (ctl().running_skill) || 'idle'; }

// ---------------------------------------------------------------------------------------------
// tabs
// ---------------------------------------------------------------------------------------------
document.querySelectorAll('.tabs button').forEach((b) => b.addEventListener('click', () => setTab(b.dataset.tab)));
function setTab(t) {
  TAB = t;
  document.querySelectorAll('.tabs button').forEach((b) => b.classList.toggle('on', b.dataset.tab === t));
  document.querySelectorAll('main.tab').forEach((m) => { m.hidden = m.id !== 'tab-' + t; });
  feeds();
  render(true);
}

// ---------------------------------------------------------------------------------------------
// camera feeds (MJPEG or polled JPEG), with an illustration when offline
// ---------------------------------------------------------------------------------------------
class Feed {
  constructor(img, scene, chip) {
    this.img = img; this.scene = scene; this.chip = chip; this.url = ''; this.poll = 0; this.timer = 0; this.gen = 0;
    img.addEventListener('load', () => { if (this.url) this.online(true); if (this.poll) this.timer = setTimeout(() => this.next(), this.poll); });
    img.addEventListener('error', () => { if (!this.url) return; this.online(false); this.timer = setTimeout(() => this.next(), 3000); });
  }
  set(url, poll, sceneUrl) {
    if (sceneUrl && this.scene.getAttribute('src') !== sceneUrl) this.scene.src = sceneUrl;
    if (url === this.url && poll === this.poll) return;
    clearTimeout(this.timer);
    this.url = url; this.poll = poll || 0;
    if (!url) { this.img.removeAttribute('src'); return; }
    this.online(false);
    this.next();
  }
  next() {
    if (!this.url) return;
    this.img.src = this.url + (this.url.includes('?') ? '&' : '?') + 't=' + Date.now();
  }
  online(ok) {
    this.img.hidden = !ok; this.scene.hidden = ok; if (this.chip) this.chip.hidden = ok;
  }
}
const camFeed = new Feed($('camImg'), $('camScene'), $('camOffline'));
const navFeed = new Feed($('navCam'), $('navCamScene'), null);
const wristFeed = new Feed($('wristImg'), $('wristScene'), $('wristOffline'));
let camMode = 'wrist', navCamMode = 'color';
function feeds() {
  const camUrl = { wrist: '/vla/stream/wrist.mjpg', base: '/vla/stream/base.mjpg', depth: '/agent/depth.jpg' }[camMode];
  camFeed.set(TAB === 'mission' ? camUrl : '', camMode === 'depth' ? 300 : 0, `/static/scenes/${camMode}.svg`);
  $('depthLegend').hidden = camMode !== 'depth';
  navFeed.set(TAB === 'navigate' ? (navCamMode === 'color' ? '/nav/frame.jpg' : '/agent/depth.jpg') : '', 250,
    `/static/scenes/${navCamMode === 'color' ? 'base' : 'depth'}.svg`);
  wristFeed.set(TAB === 'arm' ? '/vla/stream/wrist.mjpg' : '', 0, '/static/scenes/wrist.svg');
}
$('camSeg').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  camMode = b.dataset.cam;
  $('camSeg').querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
  feeds();
});
$('navCamSeg').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  navCamMode = b.dataset.ncam;
  $('navCamSeg').querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
  feeds();
});

// ---------------------------------------------------------------------------------------------
// E-STOP, header, pipeline
// ---------------------------------------------------------------------------------------------
$('estopBtn').addEventListener('click', () => api('/api/estop'));
$('clearEstop').addEventListener('click', () => api('/nav/reset'));
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') api('/api/estop'); });

function renderHeader() {
  const r = S.robot;
  const dot = (ok, warn) => `<i class="dot ${ok ? (warn ? 'warn' : 'ok') : 'bad'}"></i>`;
  const v = S.voice;
  $('health').innerHTML = [
    `<span title="${esc(r.nav.error)}">${dot(r.nav.ok)}Navigation</span>`,
    `<span title="${esc(r.vla.error)}">${dot(r.vla.ok)}VLA</span>`,
    `<span title="${esc(r.agent.error)}">${dot(r.agent.ok)}Arm agent</span>`,
    `<span title="${esc(v.error)}">${dot(v.ready || (v.enabled && !v.error), v.enabled && !v.ready)}Voice</span>`,
  ].join('');
  $('fakeChip').hidden = !S.fake;
  $('estopBanner').hidden = !nav().estop;
}

// ---------------------------------------------------------------------------------------------
// voice
// ---------------------------------------------------------------------------------------------
let rec = null, chunks = [], recState = 'idle', recStart = 0;
async function startRec() {
  if (recState !== 'idle') return;
  if (!navigator.mediaDevices || !window.MediaRecorder) { toast('Microphone needs localhost or HTTPS', true); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, noiseSuppression: true } });
    chunks = [];
    rec = new MediaRecorder(stream);
    rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
    rec.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      if (Date.now() - recStart < 350) { setRec('idle'); toast('Hold the button while you speak'); return; }
      setRec('busy');
      const blob = new Blob(chunks, { type: rec.mimeType || 'audio/webm' });
      try {
        const r = await fetch('/api/voice', { method: 'POST', headers: { 'Content-Type': blob.type }, body: blob });
        const j = await r.json();
        $('heard').innerHTML = j.text ? `Heard <q>${esc(j.text)}</q>${j.whisper_ms ? ` <span class="muted">· ${j.whisper_ms} ms</span>` : ''}` : '';
        toast(j.message || (j.ok ? 'OK' : 'Not understood'), j.ok === false);
      } catch (e) { toast('Voice upload failed', true); }
      setRec('idle');
    };
    recStart = Date.now();
    rec.start();
    setRec('rec');
  } catch (e) { toast(`Microphone: ${e.message || e}`, true); }
}
function stopRec() { if (rec && recState === 'rec') rec.stop(); }
function setRec(s) {
  recState = s;
  const b = $('micBtn');
  b.classList.toggle('rec', s === 'rec'); b.classList.toggle('busy', s === 'busy');
  $('micLabel').textContent = s === 'rec' ? 'Listening… release to send' : s === 'busy' ? 'Transcribing…' : 'Hold to talk';
}
$('micBtn').addEventListener('pointerdown', (e) => { e.preventDefault(); $('micBtn').setPointerCapture(e.pointerId); startRec(); });
$('micBtn').addEventListener('pointerup', stopRec);
$('micBtn').addEventListener('pointercancel', stopRec);
const typing = (e) => ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName);
document.addEventListener('keydown', (e) => { if (e.code === 'Space' && !e.repeat && !typing(e) && TAB === 'mission') { e.preventDefault(); startRec(); } });
document.addEventListener('keyup', (e) => { if (e.code === 'Space' && !typing(e)) stopRec(); });

// ---------------------------------------------------------------------------------------------
// buttons shared across tabs
// ---------------------------------------------------------------------------------------------
document.addEventListener('click', (e) => {
  const c = e.target.closest('[data-collect]');
  if (c) { api('/api/mission/start', { object_class: c.dataset.collect, command: `collect all ${nice(c.dataset.collect)}s` }); return; }
  const s = e.target.closest('[data-skillbtn]');
  if (s) { api('/api/skill', { name: s.dataset.skillbtn }); return; }
  const np = e.target.closest('[data-navpost]');
  if (np) { if (np.dataset.confirm && !confirm(np.dataset.confirm)) return; api('/nav' + np.dataset.navpost, {}); return; }
  const a = e.target.closest('[data-act]');
  if (a) { doAct(a.dataset.act, a.dataset); }
});
function doAct(act, d) {
  const m = {
    interrupt: () => api('/api/mission/interrupt'),
    resume: () => api('/api/mission/resume'),
    run_step: () => api('/api/mission/run_step', { step_id: d.step }),
    mark_done: () => api('/api/mission/mark_done'),
    skip: () => api('/api/mission/skip'),
    end: () => { if (confirm('End this run and drive home? Open steps are marked skipped.')) api('/api/mission/end', { go_home: true }); },
    end_here: () => api('/api/mission/end', { go_home: false }),
    replace: () => api('/api/pending/replace'),
    queue: () => api('/api/pending/queue'),
    dismiss: () => api('/api/pending/dismiss'),
    include: () => api('/api/mission/include', { key: d.key, include: d.on === '1' }),
    drive_obj: () => api('/api/skill', { name: 'drive_to_object', target: targetById(+d.id) }),
    pick_obj: () => api('/api/skill', { name: 'vla_pick', target: targetById(+d.id) }),
    del_obj: () => { if (confirm(`Remove object #${d.id} from the map?`)) api('/nav/delete_object', { id: +d.id }); },
    station: () => api('/api/skill', +d.id === 0 ? { name: 'go_home' } : { name: 'drive_to_box', target: { class: `box ${d.id}`, box: +d.id } }),
    skill: () => api('/api/skill', { name: d.name, target: d.cls ? { class: d.cls, x: 0, y: 0 } : null }),
    grip: () => api('/vla/api/gripper', { value: +d.value }),
    cancel_vla: () => api('/vla/api/episode/cancel'),
    stop_arm: () => api('/agent/api/stop'),
  };
  if (m[act]) m[act]();
}
function targetById(id) {
  const t = (nav().targets || []).find((x) => x.id === id);
  return t ? { class: t.class, x: t.x, y: t.y, id: t.id, name: `${cap(nice(t.class))} #${t.id}` } : null;
}

// ---------------------------------------------------------------------------------------------
// MISSION tab
// ---------------------------------------------------------------------------------------------
function modeChip(mode) { return mode ? `<span class="chip chip-${mode === 'auto' ? 'auto' : 'manual'}">${mode === 'auto' ? 'AUTO' : 'MANUAL'}</span>` : ''; }
function pill(st) {
  return `<span class="pill ${st.status}" title="${esc(st.message)}"><i></i>${esc(st.label)}${st.mode && st.status !== 'waiting' ? ` <sup>${st.mode === 'auto' ? 'AUTO' : 'MAN'}</sup>` : ''}</span>`;
}
function renderMission() {
  const c = ctl(), m = c.mission, cur = currentStep();
  // camera overlay
  const vEp = vla().episode || {}, vMax = (vla().models && vla().models.params && vla().models.params.max_chunks) || null;
  const vChunkChip = vEp.state === 'running' ? `<span class="chip chip-dark">Chunk ${vEp.chunks || 0}${vMax ? ' / ' + vMax : ''}</span>` : '';
  $('camNow').innerHTML = (cur ? `<span class="chip chip-dark">${modeChip(m.mode)} ${esc(cur.step.label)}${cur.item.cls ? ' · ' + esc(cur.item.name) : ''}</span>` : '') + vChunkChip;
  // voice model
  const v = S.voice;
  $('voiceModel').textContent = v.ready ? `Whisper ${v.model}` : v.error ? v.error : v.enabled ? 'Whisper loading…' : '';
  // quick buttons
  document.querySelectorAll('[data-skillbtn]').forEach((b) => { b.disabled = autoRun() || c.busy; });
  // pending
  $('pendingBox').innerHTML = c.pending ? `<div class="pending"><div style="flex:1"><b>New command: “${esc(c.pending.command)}”</b><div class="muted">A run is in progress. What should happen?</div></div>
    <button class="btn btn-sm" data-act="replace">Replace current run</button><button class="btn btn-sm btn-ghost" data-act="queue">Queue after this run</button><button class="btn btn-sm btn-ghost" data-act="dismiss">Ignore</button></div>` : '';
  // header
  if (!m) {
    $('mTitle').textContent = 'No run yet'; $('mMode').innerHTML = ''; $('mSub').textContent = 'Speak a command or use a quick action.';
    $('mActions').innerHTML = ''; $('manualBar').innerHTML = '';
    $('mTable').innerHTML = '<div class="empty">“Collect all screwdrivers” plans every screwdriver on the map, nearest first, then returns home.</div>';
    logInto($('mLog'));
    return;
  }
  const objs = m.items.filter((i) => i.cls);
  const doneN = objs.filter((i) => i.steps.every((s) => s.status === 'done' || s.status === 'skipped')).length;
  $('mTitle').textContent = m.title;
  $('mMode').innerHTML = m.state === 'running' ? modeChip(m.mode) : `<span class="chip chip-mute">${m.state.toUpperCase()}</span>`;
  $('mSub').textContent = `${m.source} · started ${hms(m.created)} · ${doneN}/${objs.length} objects${c.queued.length ? ' · queued: ' + c.queued.join(', ') : ''}`;
  let acts = '';
  if (m.state === 'running') {
    acts += m.mode === 'auto' ? '<button class="btn btn-warn" data-act="interrupt">Interrupt</button>' : `<button class="btn" data-act="resume" ${c.busy ? 'disabled' : ''}>Resume automatic</button>`;
    acts += '<button class="btn btn-red" data-act="end">End run &amp; go home</button>';
  }
  $('mActions').innerHTML = acts;
  // manual bar
  if (m.state === 'running' && m.mode === 'manual' && cur) {
    const st = cur.step;
    const why = st.status === 'failed' ? `Failed: ${esc(st.message)}` : st.status === 'interrupted' ? 'Interrupted. Continue by hand from here.' : st.status === 'running' ? 'Running (manual)…' : 'Waiting for you.';
    $('manualBar').innerHTML = `<div class="manual"><span class="chip chip-manual">MANUAL</span><div class="what"><b>Next: ${esc(st.label)}${cur.item.cls ? ' · ' + esc(cur.item.name) : ''}</b><span class="muted">${why}</span></div>
      ${c.busy ? '<button class="btn btn-warn" data-act="interrupt">Stop step</button>' : `<button class="btn" data-act="run_step" data-step="${st.id}">Run step</button><button class="btn btn-ghost" data-act="mark_done">Mark done (did it by hand)</button><button class="btn btn-ghost" data-act="skip">Skip step</button>`}</div>`;
  } else $('manualBar').innerHTML = '';
  // table
  const rows = m.items.map((it) => {
    const isCur = m.current_item === it.key;
    const started = it.steps.some((s) => s.status !== 'waiting');
    const name = it.cls ? `<span class="swatch" style="background:${clsColor(it.cls)}"></span>${esc(it.name)}` : '<b>Finish</b>';
    const inc = it.cls && m.state === 'running' && !started
      ? `<button class="btn btn-sm btn-ghost" data-act="include" data-key="${it.key}" data-on="${it.include ? 0 : 1}">${it.include ? 'Leave out' : 'Include'}</button>` : '';
    return `<tr class="${isCur ? 'cur' : ''}${it.include ? '' : ' off'}"><td>${name}</td><td>${it.box ? 'Box ' + it.box : '–'}</td><td>${it.distance_m != null && it.cls ? fmt(it.distance_m, 2) + ' m' : '–'}</td>
      <td><div class="steps">${it.steps.map(pill).join('')}</div></td><td>${inc}</td></tr>`;
  }).join('');
  $('mTable').innerHTML = `<table class="t"><thead><tr><th>Object</th><th>Box</th><th>Distance</th><th>Steps</th><th></th></tr></thead><tbody>${rows}</tbody></table>`;
  logInto($('mLog'));
}

// ---------------------------------------------------------------------------------------------
// WORKFLOW tab
// ---------------------------------------------------------------------------------------------
function node(label, msg, status, mode, extra) {
  return `<div class="node ${status}">${mode ? `<span class="tag">${modeChip(mode)}</span>` : ''}<b>${esc(label)}</b><div class="m">${esc(msg || '')}</div>${extra || ''}</div>`;
}
function renderWorkflow() {
  const m = mission();
  if (!m) { $('flow').innerHTML = '<div class="empty">No run yet. The graph of the next command appears here.</div>'; $('wTitle').textContent = 'Workflow'; $('wMode').innerHTML = ''; }
  else {
    $('wTitle').textContent = m.title;
    $('wMode').innerHTML = m.state === 'running' ? modeChip(m.mode) : `<span class="chip chip-mute">${m.state.toUpperCase()}</span>`;
    const cols = [`<div class="fcol"><h3>Command</h3>${m.chain.map((n) => node(n.name, n.detail, n.ok ? 'done' : 'failed')).join('')}</div>`];
    for (const it of m.items) {
      if (!it.include) continue;
      cols.push(`<div class="fcol"><h3>${it.cls ? esc(it.name) : 'Finish'}</h3>${it.steps.map((s) => {
        const t = s.started && s.ended ? `${fmt(s.ended - s.started, 1)} s` : s.status === 'running' ? 'running…' : '';
        return node(s.label, [t, s.message].filter(Boolean).join(' · '), s.status, s.status === 'waiting' ? '' : s.mode);
      }).join('')}</div>`);
    }
    $('flow').innerHTML = cols.join('');
  }
  ribbon($('wRibbon'), m ? m.created : Date.now() / 1000 - 600, true);
  legend($('wLegend'));
  logInto($('wLog'));
}
function ribbon(el, t0, fromPhases) {
  const now = Date.now() / 1000;
  let runs = [];
  if (fromPhases) runs = (ctl().phases || []).filter((p) => (p.end || now) >= t0).map((p) => ({ k: p.skill, a: Math.max(p.start, t0), b: p.end || now, man: p.mode === 'manual', item: p.item, ok: p.ok }));
  else runs = phaseRuns(TEL.filter((s) => s.t >= t0));
  const span = Math.max(1, now - t0);
  el.innerHTML = runs.map((r) => `<i class="${r.man ? 'man' : ''}" style="left:${((r.a - t0) / span) * 100}%;width:${Math.max(0.3, ((r.b - r.a) / span) * 100)}%;background-color:${phase(r.k).color}" title="${esc(phase(r.k).label)}${r.item ? ' · ' + esc(r.item) : ''} · ${fmt(r.b - r.a, 1)} s${r.man ? ' · manual' : ''}"></i>`).join('');
}
function legend(el) { el.innerHTML = LEGEND_PHASES.map((k) => `<span><i style="background:${phase(k).color}"></i>${phase(k).label}</span>`).join('') + '<span><i style="background:repeating-linear-gradient(135deg,#94A3B8 0 3px,#E2E8F0 3px 6px)"></i>Manual</span>'; }
function logInto(el) {
  el.innerHTML = (ctl().log || []).map((e) => `<div class="${e.level}"><time>${hms(e.t)}</time>${e.mode ? modeChip(e.mode) : ''}<span>${esc(e.text)}</span></div>`).join('') || '<div class="muted">No events yet.</div>';
}

// ---------------------------------------------------------------------------------------------
// 2D map
// ---------------------------------------------------------------------------------------------
const mapImg = new Image();
let mapVer = -1;
mapImg.onload = () => { map3d.loadWalls(); schedule(); };
function refreshMapImage() {
  const n = nav();
  if (n.map_ver !== undefined && n.map_ver !== mapVer && n.map_meta) { mapVer = n.map_ver; mapImg.src = '/nav/map.png?v=' + n.map_ver; }
}
function mapFit(cv, meta) {
  const pad = 10, W = cv.width - 2 * pad, H = cv.height - 2 * pad;
  const s = Math.min(W / meta.w, H / meta.h);
  return { s, ox: pad + (W - meta.w * s) / 2, oy: pad + (H - meta.h * s) / 2 };
}
function drawMap2D(cv, small) {
  const ctx = cv.getContext('2d'), n = nav(), meta = n.map_meta;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = '#E9EDF2'; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!meta || !meta.w) {
    ctx.fillStyle = '#475569'; ctx.font = '600 14px Inter, sans-serif'; ctx.textAlign = 'center';
    ctx.fillText(S && S.robot.nav.ok ? 'No map yet: press “Scan map 360°”' : 'Navigation page offline', cv.width / 2, cv.height / 2);
    return;
  }
  const f = mapFit(cv, meta);
  const W2P = (x, y) => [f.ox + ((x - meta.ox) / meta.res) * f.s, f.oy + (meta.h - (y - meta.oy) / meta.res) * f.s];
  if (mapImg.complete && mapImg.naturalWidth) { ctx.imageSmoothingEnabled = false; ctx.drawImage(mapImg, f.ox, f.oy, meta.w * f.s, meta.h * f.s); }
  const line = (pts, color, w, dash) => {
    if (!pts || pts.length < 2) return;
    ctx.beginPath(); pts.forEach((p, i) => { const q = W2P(p[0], p[1]); i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); });
    ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.lineJoin = 'round'; ctx.stroke(); ctx.setLineDash([]);
  };
  line(n.trail, '#93C5FD', small ? 2 : 3);
  line(n.plan_pts, '#16A34A', small ? 2 : 3, [6, 4]);
  const fs = small ? 10 : 12;
  ctx.font = `600 ${fs}px Inter, sans-serif`; ctx.textAlign = 'center';
  for (const t of n.apriltags || []) {
    const [x, y] = W2P(t.x, t.y);
    if (t.id === 0) { ctx.setLineDash([4, 3]); ctx.strokeStyle = '#334155'; ctx.lineWidth = 1.5; ctx.strokeRect(x - 14, y - 10, 28, 20); ctx.setLineDash([]); }
    else { ctx.fillStyle = '#C49660'; ctx.fillRect(x - 11, y - 8, 22, 16); ctx.strokeStyle = '#7C5A2E'; ctx.lineWidth = 1; ctx.strokeRect(x - 11, y - 8, 22, 16); }
    ctx.fillStyle = '#0F172A'; ctx.fillText(t.id === 0 ? 'Home' : `Box ${t.id}`, x, y - 13);
  }
  const cur = currentStep(), curId = cur && cur.item.nav_id;
  for (const t of n.targets || []) {
    const [x, y] = W2P(t.x, t.y), r = small ? 5 : 7;
    if (t.id === curId) { ctx.beginPath(); ctx.arc(x, y, r + 6, 0, 7); ctx.strokeStyle = '#2563EB'; ctx.lineWidth = 2.5; ctx.stroke(); }
    ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = clsColor(t.class); ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();
    if (!small) { ctx.fillStyle = '#0F172A'; ctx.fillText(`#${t.id}`, x, y - r - 5); }
  }
  const p = n.pose || n.odom_pose;
  if (p) {
    const [x, y] = W2P(p[0], p[1]), a = -p[2], R = small ? 9 : 13;
    ctx.save(); ctx.translate(x, y); ctx.rotate(a);
    ctx.beginPath(); ctx.moveTo(R, 0); ctx.lineTo(-R * 0.7, R * 0.65); ctx.lineTo(-R * 0.4, 0); ctx.lineTo(-R * 0.7, -R * 0.65); ctx.closePath();
    ctx.fillStyle = '#0F172A'; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke(); ctx.restore();
  }
}
function mapLegendHtml() {
  return Object.keys(CLS).map((c) => `<span><i class="swatch" style="background:${CLS[c]};border-radius:50%"></i>${cap(nice(c))}</span>`).join('') +
    '<span><i class="swatch" style="background:#C49660"></i>Box</span><span><i class="swatch" style="background:#93C5FD"></i>Path driven</span><span><i class="swatch" style="background:#16A34A"></i>Plan</span>';
}

// ---------------------------------------------------------------------------------------------
// 3D map: LiDAR occupancy walls + boxes + objects + robot + depth points (canvas, painter's order)
// ---------------------------------------------------------------------------------------------
const map3d = {
  yaw: -25, pitch: 52, zoom: 1, walls: [], pts: [], ptsT: 0,
  loadWalls() {
    const meta = nav().map_meta; if (!meta || !mapImg.naturalWidth) return;
    const off = document.createElement('canvas'); off.width = mapImg.naturalWidth; off.height = mapImg.naturalHeight;
    const c = off.getContext('2d'); c.drawImage(mapImg, 0, 0);
    const data = c.getImageData(0, 0, off.width, off.height).data;
    const k = Math.max(1, Math.round(0.05 / meta.res)), cell = k * meta.res, walls = [];
    for (let py = 0; py < off.height; py += k) for (let px = 0; px < off.width; px += k) {
      let occ = false;
      for (let yy = py; yy < Math.min(py + k, off.height) && !occ; yy++) for (let xx = px; xx < Math.min(px + k, off.width); xx++) if (data[(yy * off.width + xx) * 4] < 90) { occ = true; break; }
      if (occ) walls.push([meta.ox + px * meta.res, meta.oy + (meta.h - py - k) * meta.res, cell]);
    }
    this.walls = walls;
  },
  async fetchPoints() {
    if (Date.now() - this.ptsT < 900) return;
    this.ptsT = Date.now();
    try {
      const j = await (await fetch('/agent/api/depth_points')).json();
      const p = nav().pose || nav().odom_pose;
      if (!p || !j.points) { this.pts = []; return; }
      const c = Math.cos(p[2]), s = Math.sin(p[2]);
      this.pts = j.points.map((q) => [p[0] + q[0] * c - q[1] * s, p[1] + q[0] * s + q[1] * c, q[2], Math.hypot(q[0], q[1])]);
    } catch (e) { this.pts = []; }
  },
  draw(cv) {
    const ctx = cv.getContext('2d'), W = cv.width, H = cv.height, n = nav(), meta = n.map_meta;
    ctx.clearRect(0, 0, W, H); ctx.fillStyle = '#E9EDF2'; ctx.fillRect(0, 0, W, H);
    if (!meta || !meta.w) { ctx.fillStyle = '#475569'; ctx.font = '600 14px Inter, sans-serif'; ctx.textAlign = 'center'; ctx.fillText('No map yet', W / 2, H / 2); return; }
    const x0 = meta.ox, y0 = meta.oy, x1 = meta.ox + meta.w * meta.res, y1 = meta.oy + meta.h * meta.res;
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, diag = Math.hypot(x1 - x0, y1 - y0);
    const th = (this.yaw * Math.PI) / 180, ct = Math.cos(th), st = Math.sin(th);
    const ph = (this.pitch * Math.PI) / 180, sp = Math.sin(ph), cp = Math.cos(ph);
    const S = (this.zoom * Math.min(W, H) * 0.95) / diag, CX = W / 2, CY = H / 2 + H * 0.06;
    const rot = (x, y) => { const dx = x - cx, dy = y - cy; return [dx * ct - dy * st, dx * st + dy * ct]; };
    const P = (x, y, z) => { const r = rot(x, y); return [CX + S * r[0], CY - S * (r[1] * sp + z * cp)]; };
    const poly = (pts, fill, stroke, lw) => { ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.closePath(); if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1; ctx.stroke(); } };
    // floor
    poly([P(x0, y0, 0), P(x1, y0, 0), P(x1, y1, 0), P(x0, y1, 0)], '#FFFFFF', '#CBD5E1');
    ctx.strokeStyle = '#EEF1F5'; ctx.lineWidth = 1;
    for (let g = Math.ceil(x0 / 0.25) * 0.25; g < x1; g += 0.25) { const a = P(g, y0, 0), b = P(g, y1, 0); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }
    for (let g = Math.ceil(y0 / 0.25) * 0.25; g < y1; g += 0.25) { const a = P(x0, g, 0), b = P(x1, g, 0); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); }
    // flat things on the floor
    const home = (n.apriltags || []).find((t) => t.id === 0);
    if (home) { ctx.setLineDash([5, 4]); poly([P(home.x - 0.2, home.y - 0.15, 0), P(home.x + 0.2, home.y - 0.15, 0), P(home.x + 0.2, home.y + 0.15, 0), P(home.x - 0.2, home.y + 0.15, 0)], null, '#334155', 1.5); ctx.setLineDash([]); }
    const path = (pts, color, w, dash) => { if (!pts || pts.length < 2) return; ctx.beginPath(); pts.forEach((p, i) => { const q = P(p[0], p[1], 0.005); i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); }); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []); ctx.stroke(); ctx.setLineDash([]); };
    path(n.trail, '#93C5FD', 3); path(n.plan_pts, '#16A34A', 3, [6, 4]);
    // solids, painter's order (far first)
    const items = [];
    const cuboid = (x, y, w, d, a, h, top, lt, dk, z0 = 0) => {
      const ca = Math.cos(a), sa = Math.sin(a);
      const cs = [[-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2]].map((c) => [x + c[0] * ca - c[1] * sa, y + c[0] * sa + c[1] * ca]);
      items.push({ depth: rot(x, y)[1], z: z0, draw: () => {
        for (let i = 0; i < 4; i++) {
          const p = cs[i], q = cs[(i + 1) % 4];
          let nx = q[1] - p[1], ny = p[0] - q[0];
          if (nx * ((p[0] + q[0]) / 2 - x) + ny * ((p[1] + q[1]) / 2 - y) < 0) { nx = -nx; ny = -ny; }
          const nv = nx * st + ny * ct, nu = nx * ct - ny * st;
          if (nv < 0) poly([P(p[0], p[1], z0), P(q[0], q[1], z0), P(q[0], q[1], z0 + h), P(p[0], p[1], z0 + h)], nu < 0 ? lt : dk);
        }
        poly(cs.map((c) => P(c[0], c[1], z0 + h)), top);
      } });
    };
    for (const w of this.walls) cuboid(w[0] + w[2] / 2, w[1] + w[2] / 2, w[2], w[2], 0, 0.12, '#1E293B', '#94A3B8', '#64748B');
    const labels = [];
    for (const t of n.apriltags || []) {
      if (t.id === 0) { labels.push([P(t.x, t.y, 0.05), 'Home']); continue; }
      let bx = t.x, by = t.y, a = 0;
      if (t.nx !== undefined && t.ny !== undefined) { bx = t.x - t.nx * 0.08; by = t.y - t.ny * 0.08; a = Math.atan2(t.ny, t.nx); }
      cuboid(bx, by, 0.16, 0.24, a, 0.1, '#D9B382', '#C49660', '#9A7444');
      labels.push([P(bx, by, 0.2), `Box ${t.id}`]);
    }
    const cur = currentStep(), curId = cur && cur.item.nav_id;
    for (const t of n.targets || []) {
      const c = clsColor(t.class);
      cuboid(t.x, t.y, 0.07, 0.03, 0.4, t.class === 'small_block' ? 0.03 : 0.02, c, c, shade(c));
      labels.push([P(t.x, t.y, 0.1), `#${t.id}`, t.id === curId]);
    }
    for (const q of this.pts) {
      const col = magma(1 - Math.min(1, Math.max(0, (q[3] - 0.3) / 2.2)));
      items.push({ depth: rot(q[0], q[1])[1], z: q[2], draw: () => { const s = P(q[0], q[1], q[2]); ctx.fillStyle = col; ctx.fillRect(s[0] - 1.6, s[1] - 1.6, 3.2, 3.2); } });
    }
    const p = n.pose || n.odom_pose;
    if (p) {
      cuboid(p[0], p[1], 0.32, 0.26, p[2], 0.16, '#334155', '#475569', '#1E293B');
      items.push({ depth: rot(p[0], p[1])[1] - 0.2, z: 0.17, draw: () => {
        const c = Math.cos(p[2]), s = Math.sin(p[2]);
        poly([P(p[0] + c * 0.13, p[1] + s * 0.13, 0.165), P(p[0] - c * 0.07 - s * 0.08, p[1] - s * 0.07 + c * 0.08, 0.165), P(p[0] - c * 0.07 + s * 0.08, p[1] - s * 0.07 - c * 0.08, 0.165)], '#60A5FA');
      } });
    }
    items.sort((a, b) => b.depth - a.depth || a.z - b.z);
    items.forEach((i) => i.draw());
    ctx.font = '600 12px Inter, sans-serif'; ctx.textAlign = 'center';
    for (const [pt, txt, hot] of labels) {
      const w = ctx.measureText(txt).width + 10;
      ctx.fillStyle = hot ? '#2563EB' : 'rgba(255,255,255,.9)'; ctx.fillRect(pt[0] - w / 2, pt[1] - 16, w, 18);
      ctx.fillStyle = hot ? '#fff' : '#0F172A'; ctx.fillText(txt, pt[0], pt[1] - 3);
    }
  },
};
function shade(hex) { const n = parseInt(hex.slice(1), 16); const f = (v) => Math.round(v * 0.72); return `rgb(${f(n >> 16)},${f((n >> 8) & 255)},${f(n & 255)})`; }
function magma(t) {
  const st = [[26, 16, 66], [59, 15, 112], [140, 41, 129], [222, 73, 104], [251, 136, 97], [252, 233, 176]];
  const f = t * (st.length - 1), i = Math.min(st.length - 2, Math.floor(f)), u = f - i, a = st[i], b = st[i + 1];
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * u)},${Math.round(a[1] + (b[1] - a[1]) * u)},${Math.round(a[2] + (b[2] - a[2]) * u)})`;
}
let mapMode = '2d';
$('mapSeg').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  mapMode = b.dataset.map;
  $('mapSeg').querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
  $('navMap').hidden = mapMode !== '2d'; $('navMap3d').hidden = mapMode !== '3d';
  $('map3dHint').hidden = mapMode !== '3d'; $('map3dReset').hidden = mapMode !== '3d';
  if (mapMode === '3d') map3d.loadWalls();
  render(true);
});
$('map3dReset').addEventListener('click', () => { Object.assign(map3d, { yaw: -25, pitch: 52, zoom: 1 }); render(true); });
(() => {
  const cv = $('navMap3d'); let drag = null;
  cv.addEventListener('pointerdown', (e) => { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener('pointermove', (e) => {
    if (!drag) return;
    map3d.yaw += (e.clientX - drag[0]) * 0.4; map3d.pitch = Math.max(15, Math.min(89, map3d.pitch + (e.clientY - drag[1]) * 0.3));
    drag = [e.clientX, e.clientY]; map3d.draw(cv);
  });
  cv.addEventListener('pointerup', () => { drag = null; });
  cv.addEventListener('wheel', (e) => { e.preventDefault(); map3d.zoom = Math.max(0.5, Math.min(4, map3d.zoom * (e.deltaY < 0 ? 1.1 : 0.9))); map3d.draw(cv); }, { passive: false });
})();

// ---------------------------------------------------------------------------------------------
// NAVIGATE tab
// ---------------------------------------------------------------------------------------------
const DRIVE = { f: [0.12, 0], b: [-0.1, 0], l: [0, 0.5], r: [0, -0.5], s: [0, 0] };
let driveT = 0;
function driveStart(k) {
  clearInterval(driveT);
  const send = () => fetch('/nav/cmd', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ vx: DRIVE[k][0], wz: DRIVE[k][1] }) }).catch(() => {});
  send();
  if (k !== 's') driveT = setInterval(send, 100);   // the nav page stops after 0.3 s without a command
  document.querySelectorAll('#pad button').forEach((b) => b.classList.toggle('on', b.dataset.drive === k && k !== 's'));
}
function driveStop() { clearInterval(driveT); driveT = 0; driveStart('s'); }
$('pad').addEventListener('pointerdown', (e) => { const b = e.target.closest('button'); if (!b) return; b.setPointerCapture(e.pointerId); driveStart(b.dataset.drive); });
$('pad').addEventListener('pointerup', driveStop);
$('pad').addEventListener('pointercancel', driveStop);
const KEYS = { ArrowUp: 'f', ArrowDown: 'b', ArrowLeft: 'l', ArrowRight: 'r' };
let keyDown = null;
document.addEventListener('keydown', (e) => { if (TAB !== 'navigate' || typing(e) || !KEYS[e.key] || keyDown === e.key) return; e.preventDefault(); keyDown = e.key; driveStart(KEYS[e.key]); });
document.addEventListener('keyup', (e) => { if (e.key === keyDown) { keyDown = null; driveStop(); } });
window.addEventListener('blur', () => { if (driveT) driveStop(); });
$('avoidBtn').addEventListener('click', () => api('/nav/set_avoid', { on: !nav().avoid_on }));
$('stopNavBtn').addEventListener('click', () => { api('/api/skill/stop'); api('/nav/cancel_scan'); });

function renderNavigate() {
  const n = nav();
  const meta = n.map_meta;
  $('mapInfo').textContent = meta && meta.w ? `${fmt(meta.w * meta.res, 1)} × ${fmt(meta.h * meta.res, 1)} m · ${n.map_phase || ''}${n.scan_status ? ' · ' + n.scan_status : ''}` : (n.scan_status || '');
  if (mapMode === '2d') drawMap2D($('navMap'), false);
  else { map3d.fetchPoints(); map3d.draw($('navMap3d')); }
  $('mapLegend').innerHTML = mapLegendHtml() + (mapMode === '3d' ? '<span><i class="magma" style="width:60px;height:8px"></i>Depth points (near → far)</span>' : '');
  const tags = n.apriltags || [];
  $('stations').innerHTML = [0, 1, 2, 3, 4].map((id) => {
    const seen = tags.some((t) => t.id === id);
    return `<button type="button" data-act="station" data-id="${id}" ${autoRun() || ctl().busy ? 'disabled' : ''} title="${seen ? 'Drive and dock here' : 'Not seen yet: scan the map'}">${id === 0 ? 'Home' : 'Box ' + id}<span>${seen ? 'seen' : 'not seen'}</span></button>`;
  }).join('');
  $('avoidBtn').classList.toggle('on', !!n.avoid_on);
  $('avoidBtn').textContent = `Avoidance ${n.avoid_on ? 'on' : 'off'}`;
  const ts = n.targets || [], dis = autoRun() || ctl().busy ? 'disabled' : '';
  $('objInfo').textContent = `${ts.length} confirmed`;
  $('objTable').innerHTML = ts.length ? `<table class="t"><thead><tr><th>Object</th><th>Position</th><th>Score</th><th>Box</th><th></th></tr></thead><tbody>${ts.map((t) => {
    const box = (S.classes.find((c) => c.name === t.class) || {}).box;
    return `<tr><td><span class="swatch" style="background:${clsColor(t.class)}"></span>${esc(cap(nice(t.class)))} #${t.id}</td><td>${fmt(t.x, 2)}, ${fmt(t.y, 2)} m</td><td>${fmt((t.score || 0) * 100)}%</td><td>${box ? 'Box ' + box : '–'}</td>
    <td style="text-align:right;white-space:nowrap"><button class="btn btn-sm btn-ghost" data-act="drive_obj" data-id="${t.id}" ${dis}>Drive to</button> ${S.vla_classes.includes(t.class) ? `<button class="btn btn-sm btn-ghost" data-act="pick_obj" data-id="${t.id}" ${dis}>VLA pick</button>` : ''} <button class="btn btn-sm btn-ghost" data-act="del_obj" data-id="${t.id}">Remove</button></td></tr>`;
  }).join('')}</tbody></table>` : '<div class="empty">No objects yet. Scan the map to find them.</div>';
  const busy = ctl().busy || ctl().running_skill || n.nav_busy || n.scan_active;
  const actName = ctl().running_skill || (n.scan_active ? 'scan_map' : 'navigation');
  $('navActStatus').innerHTML = busy
    ? `<span class="chip chip-run">RUNNING · ${esc(cap(nice(actName)))}</span>`
    : ((ctl().log || []).length > 1 ? '<span class="chip chip-ok">IDLE · ready / finished</span>' : '<span class="chip chip-mute">IDLE</span>');
  logInto($('nLog'));
}

// ---------------------------------------------------------------------------------------------
// ARM tab
// ---------------------------------------------------------------------------------------------
const SKILL_CARDS = [
  { act: 'skill', name: 'vla_pick', cls: 'screwdriver', label: 'VLA pick screwdriver', sub: 'Runs the loaded policy' },
  { act: 'skill', name: 'vla_pick', cls: 'glue_stick', label: 'VLA pick glue stick', sub: 'Runs the loaded policy' },
  { act: 'skill', name: 'secure_grip', label: 'Secure grip', sub: 'Close gripper, carry pose' },
  { act: 'skill', name: 'release', label: 'Release', sub: 'Forward & down, open, carry pose' },
  { act: 'skill', name: 'carry_open', label: 'Carry pose', sub: 'Gripper open' },
  { act: 'grip', value: 0.95, label: 'Open gripper', sub: 'value 0.95' },
  { act: 'grip', value: 0.0, label: 'Close gripper', sub: 'value 0.0' },
  { act: 'cancel_vla', label: 'Cancel VLA', sub: 'Stops the running pick' },
  { act: 'stop_arm', label: 'Stop arm agent', sub: 'Release/nudge holds' },
];
const SETTINGS = [
  { k: 'release_forward_m', label: 'Release: forward (cm)', scale: 100 },
  { k: 'release_drop_m', label: 'Release: down (cm)', scale: 100 },
  { k: 'grip_close', label: 'Secure grip value (0 = closed)', scale: 1 },
  { k: 'gap_m', label: 'Stop gap at objects (cm)', scale: 100 },
  { k: 'vla_timeout_s', label: 'VLA timeout (s)', scale: 1 },
];
let settingsDrawn = false;
function renderArm() {
  const v = vla(), ep = v.episode || {}, c = v.compute || {}, c2 = ctl();
  const stc = { running: 'chip-run', moving_carry: 'chip-run', done: 'chip-ok', failed: 'chip-bad', canceled: 'chip-mute', idle: 'chip-mute' }[ep.state] || 'chip-mute';
  $('epState').innerHTML = `<span class="chip ${stc}">${esc((ep.state || (S.robot.vla.ok ? 'idle' : 'offline')).toUpperCase())}</span>`;
  const maxChunks = (v.models && v.models.params && v.models.params.max_chunks) || null;
  const curChunk = ep.chunks || 0;
  const kv = [['Object', cap(nice(ep.object_class)) || '–'], ['Instruction', ep.instruction || '–'], ['Chunk', maxChunks ? `${curChunk} / ${maxChunks}` : fmt(curChunk)], ['Elapsed', ep.elapsed_s != null ? fmt(ep.elapsed_s, 1) + ' s' : '–'],
    ['Chunk rate', c.chunk_hz ? fmt(c.chunk_hz, 1) + ' Hz' : '–'], ['Chunk gap', c.last_chunk_gap_ms ? fmt(c.last_chunk_gap_ms) + ' ms' : '–'], ['Image age', c.last_image_age_ms ? fmt(c.last_image_age_ms) + ' ms' : '–'], ['Result', ep.reason || ep.outcome || '–']];
  $('epKv').innerHTML = `<dl class="kv">${kv.map(([k, x]) => `<dt>${k}</dt><dd>${esc(x)}</dd>`).join('')}</dl>`;
  const totalSlots = Math.min(60, Math.max(curChunk, maxChunks || 0));
  $('chunkBar').innerHTML = Array.from({ length: totalSlots }, (_, i) => `<i${i < curChunk ? ' class="on"' : ''}></i>`).join('');
  const models = (v.models && v.models.models) || [];
  const sel = $('modelSel');
  const opts = models.map((m) => (typeof m === 'string' ? { id: m, label: m } : { id: m.id || m.name, label: m.label || m.id || m.name }));
  if (sel.dataset.sig !== JSON.stringify(opts) && document.activeElement !== sel) {
    sel.dataset.sig = JSON.stringify(opts);
    sel.innerHTML = opts.map((o) => `<option value="${esc(o.id)}">${esc(o.label)}</option>`).join('') || '<option>no models</option>';
    if (v.models && v.models.active) sel.value = v.models.active;
  }
  const mcIn = $('maxChunksIn');
  if (maxChunks && document.activeElement !== mcIn && mcIn.dataset.synced !== String(maxChunks)) {
    mcIn.dataset.synced = String(maxChunks);
    mcIn.value = maxChunks;
  }
  $('modelInfo').textContent = v.models ? `Active: ${v.models.active || 'none'}${maxChunks ? ` · max chunks: ${maxChunks}` : ''}${v.models.switching ? ' · switching…' : ''}${v.models.error ? ' · ' + v.models.error : ''}` : 'VLA page offline';
  const j = v.joints_deg || agent().joints_deg || [];
  $('joints').innerHTML = [0, 1, 2, 3, 4, 5].map((i) => `<div><b>${fmt(j[i], 1)}°</b><span>J${i + 1}</span></div>`).join('') + `<div><b>${fmt(v.gripper ?? agent().gripper, 2)}</b><span>Grip</span></div>`;
  const dis = autoRun() || c2.busy;
  $('skills').innerHTML = SKILL_CARDS.map((s) => `<button type="button" class="skill${c2.running_skill && c2.running_skill === s.name ? ' running' : ''}" data-act="${s.act}" ${s.name ? `data-name="${s.name}"` : ''} ${s.cls ? `data-cls="${s.cls}"` : ''} ${s.value !== undefined ? `data-value="${s.value}"` : ''} ${dis && s.act !== 'cancel_vla' && s.act !== 'stop_arm' ? 'disabled' : ''}><b>${esc(s.label)}</b><span>${esc(s.sub)}</span></button>`).join('');
  if (!settingsDrawn && c2.settings) {
    settingsDrawn = true;
    $('settings').innerHTML = SETTINGS.map((s) => `<label>${s.label}<input type="number" step="any" data-set="${s.k}" data-scale="${s.scale}" value="${+(c2.settings[s.k] * s.scale).toFixed(3)}"></label>`).join('') + '<button class="btn btn-sm" id="saveSettings">Save</button>';
    $('saveSettings').addEventListener('click', () => {
      const body = {}; document.querySelectorAll('[data-set]').forEach((i) => { body[i.dataset.set] = +i.value / +i.dataset.scale; });
      api('/api/settings', body).then((r) => { if (r.ok) toast('Settings saved'); });
    });
  }
}
$('modelLoad').addEventListener('click', () => api('/vla/api/model', { model: $('modelSel').value, max_chunks: parseInt($('maxChunksIn').value, 10) || 12 }));
$('applyChunks').addEventListener('click', () => {
  const model = (vla().models && vla().models.active) || $('modelSel').value;
  const max_chunks = Math.max(1, parseInt($('maxChunksIn').value, 10) || 12);
  api('/vla/api/model', { model, max_chunks }).then((r) => { if (r.ok) toast(`Max chunks set to ${max_chunks}`); });
});

// ---------------------------------------------------------------------------------------------
// DASHBOARD tab
// ---------------------------------------------------------------------------------------------
const METRICS = {
  power: { label: 'Jetson power', unit: 'W', get: (s) => s.power_w, d: 1, note: 'VDD_IN from tegrastats (Jetson module only)' },
  energy: { label: 'Energy', unit: 'J', get: (s) => s.energy_j, d: 0, note: 'cumulative since the robot agent started; per-phase energy below' },
  gpu: { label: 'GPU load', unit: '%', get: (s) => s.gpu_pct, d: 0 },
  cpu: { label: 'CPU load', unit: '%', get: (s) => s.cpu_pct, d: 0 },
  ram: { label: 'Free RAM', unit: 'GB', get: (s) => s.ram_free_gb, d: 2, note: 'MemAvailable; must stay above 1 GB' },
  temp: { label: 'SoC temperature', unit: '°C', get: (s) => s.temp_c, d: 0 },
  yolo: { label: 'YOLO inference', unit: 'ms', get: (s) => s.yolo_ms, d: 0, note: 'per frame, on the Jetson' },
  vla: { label: 'VLA chunk gap', unit: 'ms', get: (s) => s.chunk_gap_ms, d: 0, note: 'time between action chunks while picking' },
  net: { label: 'Bandwidth', unit: 'kbit/s', get: (s) => (s.kbps ? (s.kbps.nav || 0) + (s.kbps.vla || 0) + (s.kbps.agent || 0) : null), d: 0, note: 'laptop ↔ robot through this server (camera streams included)' },
};
let metric = 'power', range = 600;
$('rangeSeg').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  range = +b.dataset.range; $('rangeSeg').querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b)); render(true);
});
$('tiles').addEventListener('click', (e) => { const t = e.target.closest('[data-metric]'); if (!t) return; metric = t.dataset.metric; render(true); });
function phaseRuns(samples) {
  const runs = [];
  for (const s of samples) {
    const last = runs[runs.length - 1];
    if (last && last.k === s.phase && s.t - last.b < 2.5) last.b = s.t + 1;
    else runs.push({ k: s.phase || 'idle', a: s.t, b: s.t + 1 });
  }
  return runs;
}
function renderDashboard() {
  const s = lastTel();
  const win = TEL.filter((x) => x.t >= Date.now() / 1000 - range);
  const sub = { power: 'now', energy: 'since agent start', gpu: 'now', cpu: 'avg of cores', ram: 'of ' + fmt(s.ram_total_gb, 1) + ' GB', temp: 'max sensor', yolo: (nav().yolo_model || '').slice(0, 22), vla: s.chunk_hz ? fmt(s.chunk_hz, 1) + ' chunks/s' : 'no pick running', net: 'laptop ↔ robot' };
  $('tiles').innerHTML = Object.entries(METRICS).map(([k, m]) => `<button type="button" class="tile${k === metric ? ' on' : ''}" data-metric="${k}"><div class="k">${m.label}</div><div class="v">${fmt(m.get(s), m.d)}<small>${m.unit}</small></div><div class="s">${esc(sub[k] || '')}</div></button>`).join('');
  const M = METRICS[metric];
  $('chartTitle').textContent = M.label;
  $('chartSub').textContent = M.note || '';
  drawChart($('chart'), win, M);
  ribbon($('dRibbon'), Date.now() / 1000 - range, false);
  legend($('dLegend'));
  // per-phase time & energy
  const agg = {};
  for (const x of win) { const k = x.phase || 'idle'; agg[k] = agg[k] || { t: 0, e: 0, n: 0, v: 0 }; agg[k].t += 1; if (x.power_w != null) agg[k].e += x.power_w; const mv = M.get(x); if (mv != null) { agg[k].v += mv; agg[k].n += 1; } }
  $('phaseSum').innerHTML = Object.entries(agg).sort((a, b) => b[1].t - a[1].t).map(([k, a]) => `<div><span class="swatch" style="background:${phase(k).color}"></span>${esc(phase(k).label)}<b>${metric === 'energy' || metric === 'power' ? fmt(a.e, 0) + ' J' : (a.n ? fmt(a.v / a.n, M.d) + ' ' + M.unit : '–')}</b>${dur(a.t)}${metric === 'energy' || metric === 'power' ? ` · avg ${a.t ? fmt(a.e / a.t, 1) : '–'} W` : ' · average'}</div>`).join('');
  renderVla();
  const k = s.kbps || {};
  const rows = [['Navigation (:8888)', 'nav'], ['VLA (:8892)', 'vla'], ['Arm agent (:8893)', 'agent']].map(([n, key]) => {
    const r = S.robot[key];
    return `<tr><td><i class="dot ${r.ok ? 'ok' : 'bad'}"></i> ${n}</td><td>${fmt(k[key])} kbit/s</td><td>${r.age_s != null ? fmt(r.age_s, 1) + ' s' : '–'}</td></tr>`;
  }).join('');
  $('netTable').innerHTML = `<table class="t"><thead><tr><th>Link</th><th>Now</th><th>Last reply</th></tr></thead><tbody>${rows}</tbody></table>`;
  const v = vla(), lastVoice = (S.voice.recent || [])[0];
  $('modelsTable').innerHTML = `<table class="t"><thead><tr><th>Stage</th><th>Model</th><th>Runs on</th><th>Speed now</th></tr></thead><tbody>
    <tr><td>Speech</td><td>Whisper ${esc(S.voice.model || '(not loaded)')}</td><td>Laptop</td><td>${lastVoice ? 'last command OK' : '–'}</td></tr>
    <tr><td>Command parser</td><td>Rule-based (config/objects.yaml)</td><td>Laptop</td><td>&lt; 1 ms</td></tr>
    <tr><td>Detection</td><td>${esc(nav().yolo_model || '–')}</td><td>Jetson</td><td>${fmt(nav().yolo_ms)} ms / frame</td></tr>
    <tr><td>Pick policy</td><td>${esc((v.models || {}).active || '–')}</td><td>Jetson</td><td>${v.compute && v.compute.chunk_hz ? fmt(v.compute.chunk_hz, 1) + ' chunks/s' : 'idle'}</td></tr></tbody></table>`;
  logInto($('dLog'));
}
function drawChart(cv, data, M) {
  const ctx = cv.getContext('2d'), W = cv.width, H = cv.height, L = 52, R = 12, T = 12, B = 28;
  ctx.clearRect(0, 0, W, H);
  const pts = data.map((s) => [s.t, M.get(s)]).filter((p) => p[1] != null);
  const t1 = Date.now() / 1000, t0 = t1 - range;
  const X = (t) => L + ((t - t0) / (t1 - t0)) * (W - L - R);
  // phase bands
  for (const r of phaseRuns(data)) { if (r.k === 'idle') continue; ctx.fillStyle = phase(r.k).color + '22'; ctx.fillRect(X(r.a), T, Math.max(1, X(r.b) - X(r.a)), H - T - B); }
  let lo = Math.min(...pts.map((p) => p[1])), hi = Math.max(...pts.map((p) => p[1]));
  if (!pts.length) { lo = 0; hi = 1; }
  if (M.unit === '%') { lo = 0; hi = 100; } else { const pad = (hi - lo) * 0.15 || Math.abs(hi) * 0.1 || 1; lo = Math.max(0, lo - pad); hi += pad; }
  const Y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  ctx.strokeStyle = '#EEF1F5'; ctx.lineWidth = 1; ctx.fillStyle = '#64748B'; ctx.font = '12px Inter, sans-serif'; ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) { const v = lo + ((hi - lo) * i) / 4, y = Y(v); ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(W - R, y); ctx.stroke(); ctx.fillText(fmt(v, M.d && hi - lo < 10 ? M.d : 0), L - 8, y + 4); }
  ctx.textAlign = 'center';
  for (let i = 0; i <= 4; i++) { const t = t0 + ((t1 - t0) * i) / 4; ctx.fillText(i === 4 ? 'now' : `-${Math.round((t1 - t) / 60 * 10) / 10} min`, X(t), H - 8); }
  if (!pts.length) { ctx.fillStyle = '#475569'; ctx.font = '600 14px Inter, sans-serif'; ctx.fillText(S.robot.agent.ok || M.get !== METRICS.power.get ? 'No data yet' : 'No data: start tools/demo/robot_agent.py on the Jetson', W / 2, H / 2); cv._pts = []; return; }
  ctx.beginPath();
  let prev = null;
  for (const p of pts) { const x = X(p[0]), y = Y(p[1]); if (!prev || p[0] - prev > 3) ctx.moveTo(x, y); else ctx.lineTo(x, y); prev = p[0]; }
  ctx.strokeStyle = '#0F172A'; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.stroke();
  cv._pts = data.map((s) => ({ x: X(s.t), y: M.get(s) != null ? Y(M.get(s)) : null, s }));
  cv._M = M;
}
(() => {
  const cv = $('chart'), tip = $('chartTip');
  cv.addEventListener('pointermove', (e) => {
    if (!cv._pts || !cv._pts.length) return;
    const r = cv.getBoundingClientRect(), x = ((e.clientX - r.left) / r.width) * cv.width;
    let best = null; for (const p of cv._pts) if (p.y != null && (!best || Math.abs(p.x - x) < Math.abs(best.x - x))) best = p;
    if (!best || Math.abs(best.x - x) > 30) { tip.hidden = true; return; }
    const M = cv._M, s = best.s;
    tip.hidden = false;
    tip.innerHTML = `<b>${fmt(M.get(s), M.d)} ${M.unit}</b><br>${hms(s.t)} · <span class="swatch" style="background:${phase(s.phase).color}"></span>${esc(phase(s.phase).label)}`;
    const px = (best.x / cv.width) * r.width, py = (best.y / cv.height) * r.height;
    tip.style.left = Math.min(r.width - 180, px + 12) + 'px'; tip.style.top = Math.max(0, py - 50) + 'px';
    render(true); const ctx = cv.getContext('2d'); ctx.strokeStyle = '#94A3B8'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(best.x, 12); ctx.lineTo(best.x, cv.height - 28); ctx.stroke();
    ctx.beginPath(); ctx.arc(best.x, best.y, 4, 0, 7); ctx.fillStyle = '#0F172A'; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();
  });
  cv.addEventListener('pointerleave', () => { tip.hidden = true; render(true); });
})();
function renderVla() {
  const cv = $('vlaChart'), ctx = cv.getContext('2d'), W = cv.width, H = cv.height, L = 52, B = 26, T = 10;
  ctx.clearRect(0, 0, W, H);
  // last pick = chunk marks after the last gap > 10 s
  let marks = S.chunks || [];
  for (let i = marks.length - 1; i > 0; i--) if (marks[i].t - marks[i - 1].t > 10) { marks = marks.slice(i); break; }
  const hasSplit = TEL.some((s) => s.vlm_ms != null && s.expert_ms != null);
  $('vlaNote').textContent = hasSplit ? 'Stacked: VLM backbone (dark) vs action expert (light) per chunk.'
    : 'Each bar is one action chunk: the gap since the previous one (inference + transfer). The VLM / action-expert split appears once the policy server reports per-stage timing.';
  if (!marks.length) { ctx.fillStyle = '#475569'; ctx.font = '600 14px Inter, sans-serif'; ctx.textAlign = 'center'; ctx.fillText('No pick yet in this session', W / 2, H / 2); return; }
  const gaps = marks.map((m) => m.gap_ms || 0), hi = Math.max(400, ...gaps) * 1.1;
  const bw = Math.min(28, (W - L - 10) / marks.length - 3);
  ctx.font = '12px Inter, sans-serif'; ctx.fillStyle = '#64748B'; ctx.textAlign = 'right';
  for (let i = 0; i <= 2; i++) { const v = (hi * i) / 2, y = H - B - ((H - B - T) * i) / 2; ctx.fillText(Math.round(v) + ' ms', L - 6, y + 4); ctx.strokeStyle = '#EEF1F5'; ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(W, y); ctx.stroke(); }
  marks.forEach((m, i) => {
    const h = ((m.gap_ms || 0) / hi) * (H - B - T), x = L + 6 + i * (bw + 3);
    ctx.fillStyle = '#f47230'; roundTop(ctx, x, H - B - h, bw, h, 4);
  });
  ctx.textAlign = 'left'; ctx.fillStyle = '#475569';
  ctx.fillText(`${marks.length} chunks · median ${fmt(median(gaps))} ms`, L + 6, H - 6);
}
function roundTop(ctx, x, y, w, h, r) { r = Math.min(r, h, w / 2); ctx.beginPath(); ctx.moveTo(x, y + h); ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y); ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r); ctx.lineTo(x + w, y + h); ctx.closePath(); ctx.fill(); }
function median(a) { const b = [...a].sort((x, y) => x - y); return b.length ? b[Math.floor(b.length / 2)] : null; }

// ---------------------------------------------------------------------------------------------
// render loop
// ---------------------------------------------------------------------------------------------
function render(force) {
  if (!S) return;
  const now = performance.now();
  if (!force && now - lastRender < 200) { schedule(); return; }
  lastRender = now;
  refreshMapImage();
  renderHeader();
  if (TAB === 'mission') { renderMission(); drawMap2D($('miniMap'), true); const n = nav(); $('miniInfo').textContent = n.scan_status || ''; }
  else if (TAB === 'workflow') renderWorkflow();
  else if (TAB === 'navigate') renderNavigate();
  else if (TAB === 'arm') renderArm();
  else if (TAB === 'dashboard') renderDashboard();
}
feeds();
connect();
