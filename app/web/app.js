/* Documentation Search front end: talks to app/server.py. No external libraries. */
(function () {
'use strict';
const R = matchMedia('(prefers-reduced-motion: reduce)').matches;
const W = ms => new Promise(r => setTimeout(r, R ? 0 : ms));
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const once = (el, fn, th = .15) => new IntersectionObserver((es, o) => es.forEach(e => { if (e.isIntersecting) { fn(); o.disconnect(); } }), {threshold: th}).observe(el);

async function api(path, body) {
  const r = await fetch(path, body ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {});
  let data = {};
  try { data = await r.json(); } catch (_) { /* empty */ }
  if (!r.ok) throw new Error(data.error || `Request failed (${r.status})`);
  return data;
}

/* ---------------------------------------------------------------- tabs (sliding pill) + shortcuts */
const pill = $('.pill'), tabs = $$('#tabs button');
const place = b => { pill.style.left = b.offsetLeft + 'px'; pill.style.width = b.offsetWidth + 'px'; };
function show(id) {
  tabs.forEach(b => b.classList.toggle('on', b.dataset.p === id));
  place(tabs.find(b => b.dataset.p === id));
  $$('.page').forEach(p => p.classList.toggle('on', p.id === id));
  scrollTo({top: 0});
  history.replaceState(null, '', id === 'ask' ? location.pathname : '#' + id);
  if (id === 'eval') {
    ['#t1', '#t2', '#t3', '#t4'].forEach((s, i) => setTimeout(() => $(s) && $(s).classList.add('on'), R ? 0 : 150 + i * 120));
    once($('#bars2'), () => $('#bars2').classList.add('on'));
  }
}
requestAnimationFrame(() => place(tabs.find(b => b.classList.contains('on')) || tabs[0]));
addEventListener('resize', () => place(tabs.find(b => b.classList.contains('on'))));
tabs.forEach(b => b.onclick = () => show(b.dataset.p));
$$('[data-go]').forEach(a => a.onclick = () => show(a.dataset.go));
addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === '1') show('ask'); else if (e.key === '2') show('eval'); else if (e.key === '3') show('pdf');
  else if (e.key === 'Escape') $('#model').classList.remove('open');
  else if (e.key === '/') { e.preventDefault(); show('ask'); $('#qin').focus(); }
});
if (location.hash === '#eval' || location.hash === '#pdf') show(location.hash.slice(1));

/* ---------------------------------------------------------------- models menu with live status */
let models = [], current = localStorage.getItem('model') || null;
const dotClass = st => st === 'available' ? '' : (st === 'rate-limited' ? 'busy' : 'off');
function renderModels() {
  const m = models.find(x => x.key === current) || models[0];
  if (!m) return;
  $('#mdot').className = 'dot ' + dotClass(m.status);
  $('#mname').textContent = m.label;
  $('#mprov').textContent = m.provider;
  $('#mlist').innerHTML = models.map(x => `
    <div class="o ${x.key === current ? 'sel' : ''} ${['available', 'checking', 'not checked'].includes(x.status) ? '' : 'dis'}" data-k="${esc(x.key)}">
      <span class="dot ${dotClass(x.status)}"></span><span>${esc(x.label)} <small>${esc(x.provider)}</small></span><small>${esc(x.status)}</small></div>`).join('');
  $$('#mlist .o').forEach(o => o.onclick = e => {
    e.stopPropagation(); current = o.dataset.k; localStorage.setItem('model', current); renderModels(); $('#model').classList.remove('open');
  });
}
async function loadModels(refresh) {
  try {
    const d = await api('/api/models' + (refresh ? '?refresh=1' : ''));
    models = d.models;
    if (!localStorage.getItem('model') || !models.some(m => m.key === current) ||
        (models.find(m => m.key === current).status !== 'available' && models.some(m => m.status === 'available'))) {
      current = d.default;
    }
    renderModels();
    if (models.some(m => m.status === 'checking')) setTimeout(() => loadModels(false), 3000);
  } catch (e) { $('#mname').textContent = 'Models unavailable'; }
}
$('#mbtn').onclick = e => { e.stopPropagation(); $('#model').classList.toggle('open'); };
$('#mrefresh').onclick = e => { e.preventDefault(); e.stopPropagation(); models.forEach(m => m.status = 'checking'); renderModels(); loadModels(true); };
addEventListener('click', () => $('#model').classList.remove('open'));
loadModels(false);

/* ---------------------------------------------------------------- search mode */
let mode = 'hybrid';
$$('#modes button').forEach(b => b.onclick = () => {
  mode = b.dataset.m; $$('#modes button').forEach(x => x.classList.toggle('on', x === b));
});

/* ---------------------------------------------------------------- tiny, safe markdown renderer */
function inline(s, nSources) {
  // s is raw text (no code); escape first, then add emphasis and citations
  let h = esc(s);
  h = h.replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>').replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
  h = h.replace(/\[(\d+)\]/g, (m, n) => (+n >= 1 && +n <= nSources) ? `<sup data-s="${n}">${n}</sup>` : m);
  return h;
}
function withCode(s, nSources) {
  return s.split(/(`[^`\n]+`)/).map((p, i) => i % 2 ? `<code>${esc(p.slice(1, -1))}</code>` : inline(p, nSources)).join('');
}
function markdown(text, nSources) {
  const out = [];
  const blocks = text.replace(/\r/g, '').split(/(```[\s\S]*?```)/);
  for (const [i, b] of blocks.entries()) {
    if (i % 2) {
      const body = b.replace(/^```[^\n]*\n?/, '').replace(/```$/, '');
      out.push(`<pre>${esc(body.replace(/\n$/, ''))}</pre>`);
      continue;
    }
    for (const para of b.split(/\n{2,}/)) {
      const lines = para.split('\n').filter(l => l.trim());
      if (!lines.length) continue;
      if (lines.every(l => /^\s*([-*]|\d+\.)\s+/.test(l))) {
        const tag = /^\s*\d+\./.test(lines[0]) ? 'ol' : 'ul';
        out.push(`<${tag}>` + lines.map(l => `<li>${withCode(l.replace(/^\s*([-*]|\d+\.)\s+/, ''), nSources)}</li>`).join('') + `</${tag}>`);
      } else if (/^#{1,4}\s/.test(lines[0]) && lines.length === 1) {
        out.push(`<h4>${withCode(lines[0].replace(/^#+\s*/, ''), nSources)}</h4>`);
      } else {
        out.push(`<p>${lines.map(l => withCode(l, nSources)).join('<br>')}</p>`);
      }
    }
  }
  return out.join('');
}
function wrapWords(root) {  // split text nodes (outside <pre>) into word spans for the written-out reveal
  const walk = node => [...node.childNodes].forEach(c => {
    if (c.nodeType === 3) {
      const f = document.createDocumentFragment();
      c.textContent.split(/(\s+)/).forEach(t => {
        if (!t) return;
        if (/^\s+$/.test(t)) { f.append(t); return; }
        const s = document.createElement('span'); s.className = 'w'; s.textContent = t; f.append(s);
      });
      c.replaceWith(f);
    } else if (c.nodeType === 1 && c.tagName === 'CODE') c.classList.add('w');
    else if (c.nodeType === 1 && c.tagName !== 'PRE' && c.tagName !== 'SUP') walk(c);
  });
  walk(root);
}

/* ---------------------------------------------------------------- passage preview with the closest sentence marked */
let lastSearch = null, lastAnswer = null;
const words = s => new Set((s.toLowerCase().match(/[a-z0-9_]{3,}/g) || []));
function plain(t) { return t.replace(/```[^\n]*\n?/g, '').replace(/`/g, '').replace(/\s+/g, ' ').trim(); }
function showPeek(n, contextText, P = '', search = lastSearch) {  // P: id prefix ('' on Ask, 'p' on the PDF tab)
  const s = search && search.sources.find(x => x.n === +n);
  if (!s) return;
  const pk = $(`#${P}peek`); pk.classList.remove('on');
  const text = plain(s.text);
  const sents = text.match(/[^.!?]+[.!?]+|[^.!?]+$/g) || [text];
  const ctx = words(contextText || '');
  let best = 0, score = -1;
  sents.forEach((x, i) => { const w = words(x); let c = 0; w.forEach(t => ctx.has(t) && c++); if (c > score) { score = c; best = i; } });
  // Passages with code have few full stops, so a "sentence" can be a whole paragraph: keep the marked part short,
  // centred on where the shared words are densest, and show only a little context either side.
  let hit = sents[best].trim(), cutL = false, cutR = false;
  if (hit.length > 240) {
    const toks = [...hit.matchAll(/[A-Za-z0-9_]{3,}/g)].filter(m => ctx.has(m[0].toLowerCase()));
    const centre = toks.length ? toks[Math.floor(toks.length / 2)].index : 0;
    const a = Math.max(0, Math.min(hit.length - 240, centre - 120));
    cutL = a > 0; cutR = a + 240 < hit.length;
    hit = hit.slice(a, a + 240);
  }
  const prev = best > 0 && !cutL ? sents[best - 1].trim() : '', next = best + 1 < sents.length && !cutR ? sents[best + 1].trim() : '';
  let html = (prev ? esc(prev.length > 110 ? '…' + prev.slice(-110) : prev) + ' ' : '') + `<mark>${esc(hit)}</mark>` +
             (next ? ' ' + esc(next.length > 110 ? next.slice(0, 110) + '…' : next) : '');
  if (best > 1 || cutL) html = '&hellip; ' + html;
  if (best + 2 < sents.length || cutR) html += ' &hellip;';
  setTimeout(() => {
    $(`#${P}peekt`).textContent = `Passage ${s.n} · ${s.section ? s.section.split(' > ').pop() : s.title}`;
    $(`#${P}peekp`).innerHTML = html;
    $(`#${P}peekwhy`).textContent = 'Marked: the part of this passage that shares the most words with the answer.';
    $(`#${P}peeka`).href = s.url;
    pk.classList.add('on');
  }, R ? 0 : 160);
  $$(`#${P}ans sup`).forEach(x => x.classList.toggle('act', x.dataset.s === String(n)));
}

/* ---------------------------------------------------------------- notebook run */
const cells = ['#c1', '#c2', '#c3', '#c4', '#c5'].map(s => $(s));
const setCell = (c, state) => {
  c.className = 'cell ' + (state === 'waiting' ? '' : state);
  c.querySelector('.st').textContent = state === 'run' ? 'running' : state;
  c.querySelector('.gut').textContent = state === 'run' ? '[*]' : `[${cells.indexOf(c) + 1}]`;
};
function status(msg, err) { const s = $('#status'); s.textContent = msg || ''; s.classList.toggle('err', !!err); }
const fnTitle = x => (x.section || x.title).split(' > ').pop();
function fnWhere(x) {  // the parent path, without repeating the title shown
  const parts = (x.section || x.title).split(' > ');
  if (parts.length > 1) return x.source + ' · ' + parts.slice(0, -1).join(' › ');
  return x.source + (x.title && x.title !== parts[0] ? ' · ' + x.title : '');
}
function rowHTML(r, i, cutAfter) {
  const cls = [r.sent ? 'h' : '', cutAfter && i >= cutAfter ? 'cut' : ''].join(' ');
  return `<li class="${cls}" title="${esc(r.path)}"><b>${i + 1}</b><span>${esc(r.title)}</span></li>`;
}

let runId = 0;
async function run(question) {
  const id = ++runId;
  question = (question || $('#qin').value).trim();
  if (!question) { status('Type a question first.', true); return; }
  document.body.classList.add('busy'); $('#runbtn').disabled = true; status('');
  cells.forEach(c => setCell(c, 'waiting'));
  $$('#nb .on').forEach(e => e.classList.remove('on'));
  $('#ans').innerHTML = ''; $('#facts').innerHTML = ''; $('#fn').innerHTML = ''; $('#peek').classList.remove('on');

  $('#qshow').textContent = question;
  setCell(cells[0], 'done');
  [1, 2, 3].forEach(i => setCell(cells[i], 'run'));
  let s;
  try {
    s = await api('/api/search', {question, mode});
  } catch (e) {
    if (id !== runId) return;
    [1, 2, 3].forEach(i => setCell(cells[i], 'waiting'));
    status(e.message, true); document.body.classList.remove('busy'); $('#runbtn').disabled = false; return;
  }
  if (id !== runId) return;
  lastSearch = s;

  /* [2] keywords */
  const missing = s.tokens.filter(t => !t.in_sources).map(t => t.t);
  $('#toks').innerHTML = s.tokens.map(t => `<span class="${t.in_sources ? '' : 'miss'}" title="${t.in_sources ? 'appears in the passages sent to the model' : 'not in any passage sent to the model'}">${esc(t.t)}</span>`).join('');
  $('#tokcap').innerHTML = !s.tokens.length
    ? 'No searchable words left after removing common words, so keyword search has nothing to match; semantic search still works.'
    : missing.length
      ? `Dashed words never appear in the five passages that were sent to the model: <b>${missing.map(esc).join(', ')}</b>. Either the documentation uses other words for them, which keyword search cannot bridge, or the topic is not covered at all.`
      : 'Every keyword appears in at least one of the five passages that were sent to the model.';
  await W(250); setCell(cells[1], 'done');
  for (const t of $$('#toks span')) { if (id !== runId) return; t.classList.add('on'); await W(40); }

  /* [3] three rankings */
  const cutFor = m => (m === s.mode || (m === 'fused' && s.mode === 'hybrid')) ? 5 : 0;
  $('#rk-bm25').innerHTML = s.bm25.map((r, i) => rowHTML(r, i, s.mode === 'bm25' ? 5 : 0)).join('');
  $('#rk-dense').innerHTML = s.dense.map((r, i) => rowHTML(r, i, s.mode === 'dense' ? 5 : 0)).join('');
  $('#rk-fused').innerHTML = s.fused.map((r, i) => rowHTML(r, i, cutFor('fused'))).join('');
  const listFor = {hybrid: '#rk-fused', bm25: '#rk-bm25', dense: '#rk-dense'}[s.mode];
  const fifth = $(listFor).children[4]; if (fifth) fifth.insertAdjacentHTML('afterend', '<li class="line">cut-off: top five go to the model</li>');
  $('#ms3').textContent = `BM25 ${s.ms.bm25 < 1 ? '<1' : s.ms.bm25} ms · bge-large ${s.ms.dense} ms · RRF ${s.ms.fuse < 1 ? '<1' : s.ms.fuse} ms`;
  $('#sub-bm25').textContent = `matches words · ${s.ms.bm25 < 1 ? '<1' : s.ms.bm25} ms`;
  $('#sub-dense').textContent = `matches meaning · ${s.ms.dense} ms`;
  $('#sub-fused').textContent = s.mode === 'hybrid' ? 'top five go to the model' : 'shown for comparison';
  const ins = s.insight;
  const r = ins.dense_top_rank_in_bm25;
  $('#cap3').innerHTML =
    (r === 1 ? `Both searches put <b>${esc(ins.dense_top_title)}</b> first.`
      : r ? `Semantic search's first result, <b>${esc(ins.dense_top_title)}</b>, is only <b>#${r}</b> in keyword search.`
          : `Semantic search's first result, <b>${esc(ins.dense_top_title)}</b>, is not in keyword search's top ${ins.depth} at all.`)
    + ' Green rows are the passages that reached the model.';
  setCell(cells[2], 'done');
  for (const ol of ['#rk-bm25', '#rk-dense', '#rk-fused']) for (const li of $(ol).children) { if (id !== runId) return; li.classList.add('on'); await W(40); }

  /* [4] prompt */
  const clip = t => { const p = plain(t); return p.length > 170 ? p.slice(0, 170) + '…' : p; };
  $('#prompt').innerHTML = `<b>System</b>  ${esc(s.system)}\n\n` +
    s.sources.map(x => `<b>[${x.n}]</b> ${esc(x.source)} · ${esc(x.section || x.title)} · ${esc(clip(x.text))}`).join('\n') +
    `\n\n<b>Question</b>  ${esc(question)}`;
  setCell(cells[3], 'done');

  /* [5] answer */
  const m = models.find(x => x.key === current);
  setCell(cells[4], 'run');
  $('#ms5').textContent = m ? `asking ${m.label}…` : '';
  let a;
  try {
    a = await api('/api/answer', {question, ids: s.sources.map(x => x.id), model: current, retrieve_ms: s.ms.total});
  } catch (e) {
    if (id !== runId) return;
    setCell(cells[4], 'done');
    $('#ans').innerHTML = `<div class="errbox">${esc(e.message)}</div>`;
    $('#ms5').textContent = '';
    loadModels(false);
    document.body.classList.remove('busy'); $('#runbtn').disabled = false; return;
  }
  if (id !== runId) return;
  lastAnswer = a;
  $('#ms5').textContent = `${a.model_served} · ${a.llm_s.toFixed(1)} s`;
  if (a.refused) {
    $('#ans').innerHTML = `<div class="refusal">${esc(a.text)}</div>`;
  } else {
    $('#ans').innerHTML = markdown(a.text, s.sources.length);
    wrapWords($('#ans'));
  }
  $('#facts').innerHTML = `<div>Retrieval<b>${s.ms.total} ms</b></div><div>Generation<b>${a.llm_s.toFixed(1)} s</b></div>` +
    `<div>Passages cited<b>${a.cited.length} of ${s.sources.length}</b></div><div>Invented citations<b>${a.invalid.length}</b></div>`;
  $('#fn').innerHTML = s.sources.map(x => `<div class="${a.cited.includes(x.n) ? 'c' : ''}"><b>${x.n}</b>` +
    `<a href="${esc(x.url)}" target="_blank" rel="noopener"><span>${esc(fnTitle(x))}<small>${esc(fnWhere(x))}</small></span></a>` +
    `<em>${a.cited.includes(x.n) ? 'cited' : 'not cited'}</em></div>`).join('');
  setCell(cells[4], 'done');
  $('#figms').textContent = `${s.ms.total} ms`;

  // written-out reveal
  const ws = $$('#ans .w'), step = Math.max(8, Math.min(34, 2600 / Math.max(1, ws.length)));
  for (const el of $('#ans').children) {
    if (el.tagName === 'PRE') { await W(100); el.classList.add('on'); await W(500); continue; }
    for (const w of el.querySelectorAll('.w')) { if (id !== runId) return; w.classList.add('on'); await W(step); }
    el.querySelectorAll('sup').forEach(x => x.classList.add('on'));
  }
  $$('#ans pre').forEach(p => p.classList.add('on'));
  $$('#ans sup').forEach(x => {
    x.classList.add('on');
    x.onmouseenter = () => showPeek(x.dataset.s, (x.closest('p,li') || $('#ans')).textContent);
  });
  if (a.cited.length) showPeek(a.cited[0], a.text);
  document.body.classList.remove('busy'); $('#runbtn').disabled = false;
}

$('#qform').onsubmit = e => { e.preventDefault(); run(); };
$$('#examples button').forEach(b => b.onclick = () => { $('#qin').value = b.textContent; run(b.textContent); });
once($('#bars1'), () => $('#bars1').classList.add('on'));

/* ---------------------------------------------------------------- your PDF */
const MAX_MB = 25;
let pdfId = sessionStorage.getItem('pdfId'), pdfSearch = null, pdfRun = 0, pdfPoll = null;
const pstep = (name, state, note) => {
  const el = $(`#psteps [data-s="${name}"]`);
  el.classList.remove('go', 'ok'); if (state) el.classList.add(state === 'run' ? 'go' : 'ok');
  if (note !== undefined) el.querySelector('small').textContent = note;
};
const pstatus = (msg, err) => { const s = $('#pstatus'); s.textContent = msg || ''; s.classList.toggle('err', !!err); };
const pbar = f => { $('#pbar').classList.toggle('on', f !== null); $('#pbar i').style.width = `${Math.round(100 * (f || 0))}%`; };
function pdfReset(keepMsg) {
  clearTimeout(pdfPoll); pdfId = null; sessionStorage.removeItem('pdfId');
  ['read', 'split', 'embed', 'ask'].forEach(n => pstep(n, '', ''));
  $('#drop').classList.remove('compact'); $('#pdoc').hidden = true; $('#pres').hidden = true; pbar(null);
  $('#pdfbtn').disabled = false; $('#pdfbtn').textContent = 'Choose a PDF';
  if (!keepMsg) pstatus('');
}
async function pdfUpload(file) {
  if (!file) return;
  if (!/\.pdf$/i.test(file.name) && file.type !== 'application/pdf') { pstatus('That file is not a PDF.', true); return; }
  if (file.size > MAX_MB * 1024 * 1024) { pstatus(`That file is over ${MAX_MB} MB.`, true); return; }
  pdfReset(); $('#pdfbtn').disabled = true; $('#pdfbtn').textContent = 'Uploading…';
  pstep('read', 'run', 'uploading'); pbar(0);
  const fd = new FormData(); fd.append('file', file);
  let d;
  try {
    const r = await fetch('/api/pdf/upload', {method: 'POST', body: fd});
    d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.error || `Upload failed (${r.status})`);
  } catch (e) { pdfReset(true); pstatus(e.message, true); return; }
  pdfId = d.id; sessionStorage.setItem('pdfId', pdfId);
  $('#drop').classList.add('compact'); $('#pdfbtn').textContent = 'Reading…';
  pdfWatch();
}
async function pdfWatch() {
  let d;
  try { d = await api('/api/pdf/status?id=' + encodeURIComponent(pdfId)); }
  catch (e) { pdfReset(true); pstatus(e.message, true); return; }
  const pages = d.pages ? `${d.pages} page${d.pages > 1 ? 's' : ''}` : '';
  const scanned = d.ocr_pages && d.ocr_pages.length ? `, ${d.ocr_pages.length} scanned` : '';
  if (d.stage === 'error') { pdfReset(true); pstatus(d.error, true); return; }
  if (d.stage === 'read' || d.stage === 'ocr') {
    pstep('read', 'run', d.total ? `${d.stage === 'ocr' ? 'OCR, ' : ''}page ${Math.min(d.done + 1, d.total)} of ${d.total}` : 'opening');
    pbar(d.total ? d.done / d.total : 0);
    pstatus(d.stage === 'ocr' ? 'This page has no text layer, so it is being read with OCR (a few seconds a page).' : '');
  } else if (d.stage === 'waiting') {
    pstep('read', 'done', pages + scanned); pstep('split', 'run', 'waiting for the model');
    pstatus('Waiting for the embedding model to finish loading…');
  } else if (d.stage === 'embed') {
    pstep('read', 'done', pages + scanned); pstep('split', 'done', `${d.total} passages`);
    pstep('embed', 'run', `passage ${d.done} of ${d.total}`); pbar(d.done / d.total);
    pstatus('Embedding passages with bge-large on the CPU (a few seconds each).');
  } else if (d.stage === 'ready') {
    pstep('read', 'done', pages + scanned); pstep('split', 'done', `${d.chunks} passages`);
    pstep('embed', 'done', `${d.total_s} s in all`); pstep('ask', 'run', 'ready');
    pbar(null); pstatus(''); pdfReady(d); return;
  }
  pdfPoll = setTimeout(pdfWatch, 700);
}
function pdfReady(d) {
  $('#pdfbtn').disabled = false; $('#pdfbtn').textContent = 'Choose a different PDF';
  $('#pname').textContent = d.name;
  $('#pinfo').innerHTML = `<div>Pages<b>${d.pages}</b></div><div>Read with OCR<b>${d.ocr_pages.length ? d.ocr_pages.length : 'none'}</b></div>` +
    `<div>Passages<b>${d.chunks}</b></div><div>Indexing time<b>${d.total_s} s</b></div>`;
  $('#pdoc').hidden = false; $('#pin').focus({preventScroll: true});
}
async function pdfAsk() {
  const id = ++pdfRun, question = $('#pin').value.trim();
  const qs = (m, e) => { $('#pqstatus').textContent = m || ''; $('#pqstatus').classList.toggle('err', !!e); };
  if (!question) { qs('Type a question first.', true); return; }
  qs(''); $('#prun').disabled = true; document.body.classList.add('busy');
  $('#pres').hidden = false; $('#pq').textContent = question;
  $('#pans').innerHTML = '<p class="empty">Searching the document…</p>'; $('#pfacts').innerHTML = ''; $('#pfn').innerHTML = '';
  $('#ppeek').classList.remove('on');
  const done = () => { if (id === pdfRun) { $('#prun').disabled = false; document.body.classList.remove('busy'); } };
  let s, a;
  try {
    s = await api('/api/pdf/search', {id: pdfId, question});
    if (id !== pdfRun) return;
    pdfSearch = s;
    const m = models.find(x => x.key === current);
    $('#pans').innerHTML = `<p class="empty">Asking ${esc(m ? m.label : 'the model')}…</p>`;
    a = await api('/api/pdf/answer', {id: pdfId, question, ids: s.sources.map(x => x.id), model: current, retrieve_ms: s.ms.total});
  } catch (e) {
    if (id !== pdfRun) return;
    $('#pans').innerHTML = `<div class="errbox">${esc(e.message)}</div>`; loadModels(false); done();
    if (/no longer loaded|Upload a PDF/.test(e.message)) pdfReset(true);
    return;
  }
  if (id !== pdfRun) return;
  // rankings (collapsed by default)
  const rows = (list) => list.map((r, i) => `<li class="${r.sent ? 'h' : ''}" title="${esc(r.path)}"><b>${i + 1}</b><span>${esc(r.title)}</span></li>`).join('');
  $('#prk-bm25').innerHTML = s.bm25.length ? rows(s.bm25) : '<li class="empty">no passage shares a word with the question</li>';
  $('#prk-dense').innerHTML = rows(s.dense); $('#prk-fused').innerHTML = rows(s.fused);
  $('#psub-bm25').textContent = `matches words · ${s.ms.bm25 < 1 ? '<1' : s.ms.bm25} ms`;
  $('#psub-dense').textContent = `matches meaning · ${s.ms.dense} ms`;
  const r = s.insight.dense_top_rank_in_bm25;
  $('#pcap').innerHTML = s.insight.bm25_empty ? 'Keyword search found no passage sharing a word with the question; the answer relies on semantic search.'
    : r === 1 ? 'Both searches put the same passage first.'
    : r ? `Semantic search's first passage is <b>#${r}</b> in keyword search.` : `Semantic search's first passage is not in keyword search's results at all.`;
  // answer
  if (a.refused) $('#pans').innerHTML = `<div class="refusal">${esc(a.text)}</div>`;
  else { $('#pans').innerHTML = markdown(a.text, s.sources.length); wrapWords($('#pans')); }
  $('#pfacts').innerHTML = `<div>Retrieval<b>${s.ms.total} ms</b></div><div>Generation<b>${a.llm_s.toFixed(1)} s</b></div>` +
    `<div>Passages cited<b>${a.cited.length} of ${s.sources.length}</b></div><div>Invented citations<b>${a.invalid.length}</b></div>`;
  $('#pfn').innerHTML = s.sources.map(x => `<div class="${a.cited.includes(x.n) ? 'c' : ''}"><b>${x.n}</b>` +
    `<a href="${esc(x.url)}" target="_blank" rel="noopener"><span>${esc(x.section)}<small>${esc(plain(x.text).slice(0, 70))}…</small></span></a>` +
    `<em>${a.cited.includes(x.n) ? 'cited' : 'not cited'}</em></div>`).join('');
  const ws = $$('#pans .w'), step = Math.max(8, Math.min(34, 2600 / Math.max(1, ws.length)));
  for (const el of $('#pans').children) {
    if (el.tagName === 'PRE') { el.classList.add('on'); continue; }
    for (const w of el.querySelectorAll('.w')) { if (id !== pdfRun) return; w.classList.add('on'); await W(step); }
  }
  $$('#pans pre').forEach(p => p.classList.add('on'));
  $$('#pans sup').forEach(x => {
    x.classList.add('on');
    x.onmouseenter = () => showPeek(x.dataset.s, (x.closest('p,li') || $('#pans')).textContent, 'p', pdfSearch);
  });
  if (a.cited.length) showPeek(a.cited[0], a.text, 'p', pdfSearch);
  done();
}
$('#pdfbtn').onclick = () => $('#pdfin').click();
$('#pdfin').onchange = () => { pdfUpload($('#pdfin').files[0]); $('#pdfin').value = ''; };
$('#pother').onclick = () => { pdfReset(); $('#pdfin').click(); };
$('#pform').onsubmit = e => { e.preventDefault(); pdfAsk(); };
const drop = $('#drop');
['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => pdfUpload(e.dataTransfer.files[0]));
addEventListener('dragover', e => e.preventDefault()); addEventListener('drop', e => e.preventDefault());  // a missed drop must not open the file
if (pdfId) { $('#drop').classList.add('compact'); pdfWatch(); }  // a PDF uploaded earlier in this tab may still be loaded

/* ---------------------------------------------------------------- wait for the index, then run the first example */
async function waitReady() {
  const t0 = Date.now();
  for (;;) {
    let h;
    try { h = await api('/api/health'); } catch (_) { h = {ready: false}; }
    if (h.ready) { status(''); return true; }
    if (h.error) { status('The search index failed to load: ' + h.error, true); return false; }
    status(`Loading the search index and the bge-large model… ${Math.round((Date.now() - t0) / 1000)} s`);
    await new Promise(r => setTimeout(r, 1500));
  }
}
$('#runbtn').disabled = true;
waitReady().then(ok => { $('#runbtn').disabled = !ok; if (ok) run(); });
})();
