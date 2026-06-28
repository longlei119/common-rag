
const API = '';
let recentQueries = [];

function $(id){return document.getElementById(id);}
function esc(s){return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function toast(msg, level){
  const t = $('toast');
  t.textContent = msg;
  t.className = 'toast show' + (level ? ' '+level : '');
  setTimeout(()=>{ t.className = 'toast'; }, 3000);
}
function goto(page){
  location.hash = '#' + page;
}

// 路由
const items = document.querySelectorAll('.menu-item');
const pages = document.querySelectorAll('.page');
function route(){
  const hash = (location.hash || '#dashboard').slice(1);
  items.forEach(a => a.classList.toggle('active', a.dataset.page === hash));
  pages.forEach(p => p.classList.toggle('active', p.id === 'page-' + hash));
  if (hash === 'dashboard') loadDashboard();
  if (hash === 'config') loadConfig();
  if (hash === 'ingest') refreshDocs();
  if (hash === 'evaluate') {}
  if (hash === 'monitor') loadMetrics();
}
window.route = route;  // 暴露到全局
items.forEach(a => a.addEventListener('click', () => setTimeout(route, 0)));
window.addEventListener('hashchange', route);

// ===== 总览 =====
async function loadDashboard(){
  const r = await fetch(API + '/docs');
  const data = await r.json();
  const docs = data.docs || [];
  const totalChunks = docs.reduce((s, d) => s + (d.chunk_count||0), 0);
  $('dash-kpis').innerHTML = `
    <div class="kpi"><div class="kpi-label">文档总数</div><div class="kpi-value">${docs.length}</div><div class="kpi-foot">全部租户</div></div>
    <div class="kpi"><div class="kpi-label">Chunk 总数</div><div class="kpi-value">${totalChunks}</div><div class="kpi-foot">平均 ${docs.length?Math.round(totalChunks/docs.length):0} / 文档</div></div>
    <div class="kpi"><div class="kpi-label">租户数</div><div class="kpi-value">${new Set(docs.map(d=>d.tenant_id)).size}</div><div class="kpi-foot">—</div></div>
    <div class="kpi"><div class="kpi-label">最近查询</div><div class="kpi-value">${recentQueries.length}</div><div class="kpi-foot">本次会话</div></div>
  `;
  if (!docs.length) {
    $('dash-docs').innerHTML = '<tr><td colspan="4" class="empty">暂无文档，去 <a class="link" onclick="goto(\'ingest\')">入库</a> 灌一份</td></tr>';
  } else {
    $('dash-docs').innerHTML = docs.slice(0, 5).map(d => `
      <tr>
        <td class="mono" style="font-family:ui-monospace,Consolas,monospace;font-size:11px">${esc(d.doc_id)}</td>
        <td>${esc(d.tenant_id)}</td>
        <td>${d.chunk_count}</td>
        <td><button class="link" onclick="openDocDrawer('${esc(d.doc_id)}')">详情</button></td>
      </tr>`).join('');
  }
  if (!recentQueries.length) {
    $('dash-queries').innerHTML = '<li class="empty">去 <a class="link" onclick="goto(\'retrieve\')">检索调试</a> 试一次</li>';
  } else {
    $('dash-queries').innerHTML = recentQueries.slice(-5).reverse().map(q => `
      <li><div class="q-text">${esc(q.query)}</div><div class="q-meta">${q.mode} · ${q.latency_ms}ms · 置信 ${q.confidence}</div></li>`).join('');
  }
}

// ===== 配置管理 =====
async function loadConfig(){
  const r = await fetch(API + '/admin/config');
  const c = await r.json();
  $('emb-provider').value = c.embedder.provider;
  $('emb-model').value = c.embedder.model || '';
  $('emb-dim').value = c.embedder.dim || 128;
  $('emb-device').value = c.embedder.device || 'cpu';
  $('emb-base-url').value = c.embedder.base_url || '';
  $('emb-api-key').value = '';
  $('vs-provider').value = c.vector_store.provider;
  $('vs-uri').value = c.vector_store.uri || '';
  $('vs-prefix').value = c.vector_store.collection_prefix;
  $('kw-provider').value = c.keyword_store.provider;
  $('kw-k1').value = c.keyword_store.k1;
  $('kw-b').value = c.keyword_store.b;
  $('rr-provider').value = c.reranker.provider || '';
  $('rr-top-k').value = c.reranker.top_k;
  $('llm-provider').value = c.llm.provider || 'stub';
  $('llm-model').value = c.llm.model || '';
  $('llm-base-url').value = c.llm.base_url || '';
  $('llm-api-key').value = '';
  $('ag-max-steps').value = c.agent.max_steps;
  $('ag-conf').value = c.agent.conf_thresh;
  $('ig-chunk-size').value = c.ingest.chunk_size;
  $('ig-chunk-overlap').value = c.ingest.chunk_overlap;
  $('rt-top-k').value = c.retrieval.top_k;
  $('rt-rrf-k').value = c.retrieval.rrf_k;
  $('rt-mmr-lambda').value = c.retrieval.mmr_lambda;
  $('rt-use-mmr').checked = c.retrieval.use_mmr;
  $('side-tenant').textContent = c.tenant.default;
  const y = await fetch(API + '/admin/config.yaml');
  $('cfg-yaml').textContent = await y.text();
}
async function saveConfig(){
  const payload = {
    embedder: {
      provider: $('emb-provider').value,
      model: $('emb-model').value || null,
      dim: +$('emb-dim').value,
      device: $('emb-device').value,
      base_url: $('emb-base-url').value || null,
    },
    vector_store: { provider: $('vs-provider').value, uri: $('vs-uri').value || null, collection_prefix: $('vs-prefix').value },
    keyword_store: { provider: $('kw-provider').value, k1: +$('kw-k1').value, b: +$('kw-b').value },
    reranker: { provider: $('rr-provider').value || null, top_k: +$('rr-top-k').value },
    llm: { provider: $('llm-provider').value, model: $('llm-model').value || null, base_url: $('llm-base-url').value || null },
    agent: { max_steps: +$('ag-max-steps').value, conf_thresh: +$('ag-conf').value },
    ingest: { chunk_size: +$('ig-chunk-size').value, chunk_overlap: +$('ig-chunk-overlap').value },
    retrieval: { top_k: +$('rt-top-k').value, rrf_k: +$('rt-rrf-k').value, mmr_lambda: +$('rt-mmr-lambda').value, use_mmr: $('rt-use-mmr').checked },
  };
  const r = await fetch(API + '/admin/config', { method: 'PATCH', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) });
  if (r.ok) { toast('配置已保存（注：已实例化的 embedder/store 不会重建）'); loadConfig(); }
  else { toast('保存失败: ' + (await r.text()), 'bad'); }
}
function exportYaml(){
  fetch(API + '/admin/config.yaml').then(r => r.text()).then(t => {
    const blob = new Blob([t], { type: 'text/yaml' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'standard-rag-config.yaml';
    a.click();
  });
}

// ===== 文档入库 =====
let docsPage = 1;
let docsTotal = 0;
let docsTotalPages = 0;

const dropzone = $('dropzone');
const fileInput = $('file-input');
dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.style.borderColor = 'var(--primary)'; });
dropzone.addEventListener('dragleave', () => { dropzone.style.borderColor = ''; });
dropzone.addEventListener('drop', e => {
  e.preventDefault();
  dropzone.style.borderColor = '';
  if (e.dataTransfer.files.length) ingestFiles(e.dataTransfer.files);
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) ingestFiles(fileInput.files);
  fileInput.value = '';
});
async function uploadOne(file){
  const fd = new FormData();
  fd.append('file', file);
  const r = await fetch(API + '/upload', { method: 'POST', body: fd });
  if (!r.ok) throw new Error('上传失败: ' + await r.text());
  return await r.json();
}
async function ingestFiles(fileList){
  const files = Array.from(fileList);
  if (!files.length) return;
  const tenant = $('ingest-tenant').value.trim() || 'default';
  const groups = $('ingest-groups').value.trim().split(',').map(s=>s.trim()).filter(Boolean);
  const kb = $('ingest-kb').value.trim();
  const meta = kb ? { kb_id: kb } : null;
  toast(`正在上传 ${files.length} 个文件...`);
  let ok = 0, fail = 0;
  for (const file of files){
    try {
      const up = await uploadOne(file);
      const r = await fetch(API + '/ingest', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ source: up.source, tenant_id: tenant, access_groups: groups, meta }) });
      if (r.ok) {
        const d = await r.json();
        ok++;
        toast(`${file.name} → ${d.doc_id} · ${d.chunk_count} chunks`);
      } else {
        fail++;
        toast(`${file.name} 入库失败: ${await r.text()}`, 'bad');
      }
    } catch(e) {
      fail++;
      toast(`${file.name} 上传失败: ${e.message}`, 'bad');
    }
  }
  toast(`完成：成功 ${ok} / 失败 ${fail}`, fail ? 'warn' : '');
  refreshDocs();
}
async function ingestSource(){
  const source = $('ingest-source').value.trim();
  if (!source) { toast('请填写文件路径', 'warn'); return; }
  const tenant = $('ingest-tenant').value.trim() || 'default';
  const groups = $('ingest-groups').value.trim().split(',').map(s=>s.trim()).filter(Boolean);
  const kb = $('ingest-kb').value.trim();
  const meta = kb ? { kb_id: kb } : null;
  const r = await fetch(API + '/ingest', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({ source, tenant_id: tenant, access_groups: groups, meta }) });
  if (r.ok) {
    const d = await r.json();
    toast(`入库成功：${d.doc_id} · ${d.chunk_count} chunks`);
    refreshDocs();
  } else {
    toast('入库失败: ' + (await r.text()), 'bad');
  }
}
async function refreshDocs(){
  const pageSize = +$('docs-page-size').value || 20;
  const r = await fetch(API + '/docs?page=' + docsPage + '&page_size=' + pageSize);
  const data = await r.json();
  const docs = data.docs || [];
  docsTotal = data.total || 0;
  docsTotalPages = data.total_pages || 1;

  // 更新分页信息
  $('docs-pagination').textContent = `共 ${docsTotal} 条`;
  $('docs-page-info').textContent = `第 ${docsPage} / ${docsTotalPages} 页`;
  $('docs-prev').disabled = docsPage <= 1;
  $('docs-next').disabled = docsPage >= docsTotalPages;

  if (!docs.length) {
    $('ingest-docs').innerHTML = '<tr><td colspan="5" class="empty">暂无文档</td></tr>';
    return;
  }
  $('ingest-docs').innerHTML = docs.map(d => `
    <tr>
      <td class="mono" style="font-family:ui-monospace,Consolas,monospace;font-size:11px">${esc(d.doc_id)}</td>
      <td>${esc(d.source||'—')}</td>
      <td>${esc(d.tenant_id)}</td>
      <td>${d.chunk_count}</td>
      <td><button class="link" onclick="openDocDrawer('${esc(d.doc_id)}')">详情</button> <button class="link" onclick="deleteDoc('${esc(d.doc_id)}')">删除</button></td>
    </tr>`).join('');
}
function docsPrev(){
  if (docsPage > 1) { docsPage--; refreshDocs(); }
}
function docsNext(){
  if (docsPage < docsTotalPages) { docsPage++; refreshDocs(); }
}
async function deleteDoc(docId){
  if (!confirm(`确认删除 ${docId}？`)) return;
  const r = await fetch(API + '/docs/' + encodeURIComponent(docId), { method: 'DELETE' });
  if (r.ok) { toast(`已删除 ${docId}`); refreshDocs(); }
  else { toast('删除失败: ' + (await r.text()), 'bad'); }
}

// ===== 文档分块抽屉 =====
let currentDoc = null;
async function openDocDrawer(docId){
  const r = await fetch(API + '/docs/' + encodeURIComponent(docId));
  if (!r.ok) { toast('加载文档失败: ' + (await r.text()), 'bad'); return; }
  const doc = await r.json();
  currentDoc = doc;
  $('dd-title').textContent = doc.source || doc.doc_id;
  $('dd-sub').textContent = doc.doc_id;
  $('dd-docid').textContent = doc.doc_id;
  $('dd-tenant').textContent = doc.tenant_id;
  $('dd-source').textContent = doc.source || '—';
  $('dd-acl').textContent = (doc.access_groups||[]).join(', ') || '—';
  $('dd-chunks-count').textContent = doc.chunk_count;
  $('dd-meta').textContent = JSON.stringify(doc.meta||{});
  renderChunks();
  $('doc-drawer').classList.add('open');
}
function renderChunks(){
  if (!currentDoc) return;
  let list = (currentDoc.chunks||[]).slice();
  const q = ($('dd-filter').value || '').trim().toLowerCase();
  if (q) list = list.filter(c => (c.content||'').toLowerCase().includes(q) || (c.section||'').toLowerCase().includes(q) || (c.chunk_id||'').toLowerCase().includes(q));
  if ($('dd-parents').checked) list = list.filter(c => !c.parent_chunk_id);
  if ($('dd-sort').value === 'tokens') list.sort((a,b)=>(b.tokens||0)-(a.tokens||0));
  else if ($('dd-sort').value === 'section') list.sort((a,b)=>(a.section||'').localeCompare(b.section||''));
  const parents = list.filter(c => !c.parent_chunk_id).length;
  const children = list.length - parents;
  const totalTok = list.reduce((s,c)=>s+(c.tokens||0), 0);
  $('dd-n-parent').textContent = parents;
  $('dd-n-child').textContent = children;
  $('dd-avg-tok').textContent = list.length ? Math.round(totalTok/list.length) : 0;
  $('dd-sum-tok').textContent = totalTok;
  const container = $('dd-chunks');
  if (!list.length) { container.innerHTML = '<div class="dd-empty">无匹配 chunk</div>'; return; }
  container.innerHTML = list.map(c => {
    const isParent = !c.parent_chunk_id;
    const cls = ['dd-chunk', isParent ? 'parent' : 'child'];
    if (!$('dd-content').checked) cls.push('collapsed');
    const tags = [
      isParent ? '<span class="dd-ch-tag parent-tag">PARENT</span>' : '<span class="dd-ch-tag">CHILD</span>',
      c.is_table ? '<span class="dd-ch-tag" style="background:var(--tag-warn-bg);color:var(--warn)">TABLE</span>' : ''
    ].join('');
    return `<div class="${cls.join(' ')}">
      <div class="dd-ch-head">
        <span class="dd-ch-id">${esc(c.chunk_id)}</span>${tags}
        <span class="dd-ch-section">${esc(c.section||'')}</span>
        <span class="dd-ch-tokens">${c.tokens||0} tok</span>
      </div>
      <div class="dd-ch-body">${esc(c.content||'')}</div>
      <span class="dd-ch-expand" data-toggle>${$('dd-content').checked?'收起':'展开'}</span>
    </div>`;
  }).join('');
  container.querySelectorAll('[data-toggle]').forEach(el => {
    el.addEventListener('click', () => {
      const card = el.closest('.dd-chunk');
      card.classList.toggle('collapsed');
      el.textContent = card.classList.contains('collapsed') ? '展开' : '收起';
    });
  });
}
$('dd-filter').addEventListener('input', renderChunks);
$('dd-sort').addEventListener('change', renderChunks);
$('dd-parents').addEventListener('change', renderChunks);
$('dd-content').addEventListener('change', renderChunks);
document.querySelectorAll('[data-close]').forEach(el => el.addEventListener('click', () => $('doc-drawer').classList.remove('open')));

// ===== 检索调试 =====
async function runRetrieve(){
  const t0 = performance.now();
  const body = {
    query: $('ret-query').value,
    tenant_id: $('ret-tenant').value || 'default',
    top_k: +$('ret-topk').value || 10,
    user_groups: ($('ret-groups').value||'').split(',').map(s=>s.trim()).filter(Boolean),
  };
  const r = await fetch(API + '/retrieve', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const dt = (performance.now() - t0).toFixed(0);
  if (!r.ok) { toast('检索失败: ' + (await r.text()), 'bad'); return; }
  const data = await r.json();
  const results = data.results || [];
  $('ret-trace-meta').textContent = `${dt} ms · ${results.length} hits`;
  $('ret-trace').innerHTML = `<li><div class="trace-step">检索</div><div class="trace-body">HybridRetriever（BM25 + Dense + RRF + MMR）· 召回 ${results.length} chunks</div></li>`;
  $('ret-hits-meta').textContent = `${results.length} hits`;
  $('ret-chunks').innerHTML = results.length ? results.map((r,i) => `
    <li>
      <div class="ch-head">
        <span class="ch-rank">${i+1}</span>
        <span class="ch-score">${r.score.toFixed(3)}</span>
        <span class="ch-src">${esc(r.doc_id)} · ${esc(r.section||'')}</span>
      </div>
      <div class="ch-body">${esc(r.content.slice(0, 200))}${r.content.length>200?'...':''}</div>
      <div class="ch-meta">${JSON.stringify(r.scores||{})}</div>
    </li>`).join('') : '<li class="empty">无召回</li>';
  $('ret-answer').textContent = '（点击"问答"按钮生成答案）';
  $('ret-ans-meta').textContent = '—';
  recentQueries.push({ query: body.query, mode: 'retrieve', latency_ms: dt, confidence: '-' });
}
async function runAnswer(){
  const t0 = performance.now();
  const body = {
    query: $('ret-query').value,
    tenant_id: $('ret-tenant').value || 'default',
    top_k: +$('ret-topk').value || 10,
    user_groups: ($('ret-groups').value||'').split(',').map(s=>s.trim()).filter(Boolean),
    mode: $('ret-mode').value,
  };
  const r = await fetch(API + '/answer', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const dt = (performance.now() - t0).toFixed(0);
  if (!r.ok) { toast('问答失败: ' + (await r.text()), 'bad'); return; }
  const data = await r.json();
  $('ret-trace-meta').textContent = `${data.mode} · ${dt} ms · 置信 ${data.confidence.toFixed(3)}`;
  $('ret-trace').innerHTML = (data.trace||[]).map(t => `<li><div class="trace-step">${esc(t.step||'')}</div><div class="ch-body">${esc(JSON.stringify(t, null, 2))}</div></li>`).join('');
  $('ret-hits-meta').textContent = `${(data.results||[]).length} hits`;
  $('ret-chunks').innerHTML = (data.results||[]).length ? data.results.map((r,i) => `
    <li>
      <div class="ch-head"><span class="ch-rank">${i+1}</span><span class="ch-score">${r.score.toFixed(3)}</span><span class="ch-src">${esc(r.doc_id)} · ${esc(r.section||'')}</span></div>
      <div class="ch-body">${esc((r.content||'').slice(0,200))}</div>
    </li>`).join('') : '<li class="empty">无召回</li>';
  $('ret-answer').textContent = data.answer || '(空)';
  $('ret-ans-meta').textContent = `mode=${data.mode} · confidence=${data.confidence.toFixed(3)}`;
  recentQueries.push({ query: body.query, mode: data.mode, latency_ms: dt, confidence: data.confidence.toFixed(2) });
}

// ===== 评估中心 =====
async function runEval(benchmark){
  benchmark = benchmark || 'mini';
  $('eval-meta').textContent = '运行中...';
  $('eval-result').innerHTML = '<tr><td colspan="7" class="empty">运行中...</td></tr>';
  $('eval-samples').innerHTML = '<tr><td colspan="6" class="empty">运行中...</td></tr>';
  const t0 = performance.now();
  const r = await fetch(API + '/admin/eval?benchmark=' + encodeURIComponent(benchmark) + '&top_k=10', { method: 'POST' });
  const dt = (performance.now() - t0).toFixed(0);
  if (!r.ok) { toast('评估失败: ' + (await r.text()), 'bad'); return; }
  const d = await r.json();
  $('eval-meta').textContent = `${benchmark} · ${dt} ms`;
  $('eval-result').innerHTML = `<tr>
    <td>${d.num_samples}</td>
    <td>${d.recall_at_5}</td>
    <td>${d.recall_at_10}</td>
    <td>${d.ndcg_at_10}</td>
    <td>${d.mrr_at_10}</td>
    <td>${d.latency_p50_ms}</td>
    <td>${d.latency_p95_ms}</td>
  </tr>`;
  $('eval-samples').innerHTML = (d.per_sample||[]).map(s => `
    <tr>
      <td>${esc(s.query_id)}</td>
      <td>${esc(s.query)}</td>
      <td>${s.latency_ms}</td>
      <td>${s.recall_at_5}</td>
      <td>${s.recall_at_10}</td>
      <td>${esc((s.hit_doc_ids||[]).join(', '))}</td>
    </tr>`).join('');
  toast(`评估完成：Recall@10=${d.recall_at_10}`);
}

// ===== Golden Dataset =====
let goldenPage = 1;
let goldenTotalPages = 1;
let goldenBenchmark = 'dureader';

async function loadGolden(benchmark){
  benchmark = benchmark || goldenBenchmark;
  goldenBenchmark = benchmark;
  goldenPage = 1;
  await refreshGolden();
}

async function refreshGolden(){
  const pageSize = 20;
  const r = await fetch(API + '/admin/golden?benchmark=' + goldenBenchmark + '&page=' + goldenPage + '&page_size=' + pageSize);
  if (!r.ok) { toast('加载失败: ' + (await r.text()), 'bad'); return; }
  const data = await r.json();

  goldenTotalPages = data.total_pages || 1;
  $('golden-meta').textContent = `共 ${data.total} 条 · 可用 ${data.available_count} 条`;
  $('golden-page-info').textContent = `第 ${goldenPage} / ${goldenTotalPages} 页`;
  $('golden-prev').disabled = goldenPage <= 1;
  $('golden-next').disabled = goldenPage >= goldenTotalPages;

  const samples = data.samples || [];
  if (!samples.length) {
    $('golden-samples').innerHTML = '<tr><td colspan="5" class="empty">暂无数据</td></tr>';
    return;
  }
  $('golden-samples').innerHTML = samples.map(s => `
    <tr>
      <td style="font-size:11px;font-family:monospace">${esc(s.query_id)}</td>
      <td>${esc(s.query.slice(0,50))}${s.query.length>50?'...':''}</td>
      <td>${s.positive_docs_count}</td>
      <td>${s.positive_docs_available ? '<span class="tag ok">可用</span>' : '<span class="tag warn">不可用</span>'}</td>
      <td><button class="link" onclick="viewGoldenSample('${esc(s.query_id)}')">详情</button></td>
    </tr>`).join('');
}

function goldenPrev(){
  if (goldenPage > 1) { goldenPage--; refreshGolden(); }
}
function goldenNext(){
  if (goldenPage < goldenTotalPages) { goldenPage++; refreshGolden(); }
}

async function viewGoldenSample(queryId){
  const r = await fetch(API + '/admin/golden/' + encodeURIComponent(queryId) + '?benchmark=' + goldenBenchmark);
  if (!r.ok) { toast('加载失败: ' + (await r.text()), 'bad'); return; }
  const data = await r.json();

  // 显示详情
  const details = `
【查询】${data.query}

【相关文档】${data.positive_doc_ids.join(', ')}

【检索结果】Recall: ${(data.recall * 100).toFixed(1)}%
${(data.retrieved_results||[]).map((r,i) => `${i+1}. ${r.is_positive ? '✓' : '✗'} ${r.doc_id} (${r.score.toFixed(3)})`).join('\n')}
  `;
  toast(details.substring(0, 200), 'warn');

  // 也可以跳转到检索调试页面
  $('ret-query').value = data.query;
  $('ret-tenant').value = 'dureader';
  goto('retrieve');
}
}

// ===== 监控 =====
async function loadMetrics(){
  try {
    const r = await fetch(API + '/metrics');
    const m = await r.json();
    const fmt = v => (v === undefined || v === null) ? '—' : (typeof v === 'number' ? (v >= 1 ? v.toFixed(0) : (v*100).toFixed(1) + '%') : v);
    const setK = (id, v) => { const el = $(id); if (el) el.textContent = v; };
    setK('kpi-dup', m.duplicate_rate !== undefined ? (m.duplicate_rate*100).toFixed(2)+'%' : '—');
    setK('kpi-inv', m.invalid_rate !== undefined ? (m.invalid_rate*100).toFixed(2)+'%' : '—');
    setK('kpi-noise', m.retrieval_noise_rate !== undefined ? (m.retrieval_noise_rate*100).toFixed(2)+'%' : '—');
    setK('kpi-p95', m.retrieve_p95_ms !== undefined ? m.retrieve_p95_ms.toFixed(0)+'ms' : '—');
    setK('kpi-cache', m.cache_hit_rate !== undefined ? (m.cache_hit_rate*100).toFixed(1)+'%' : '—');
    setK('kpi-qtotal', m.query_total !== undefined ? m.query_total : '—');
    const pre = $('metrics-pre');
    if (pre) pre.textContent = JSON.stringify(m, null, 2);
    loadLogs();
  } catch (e) { toast('加载监控失败: ' + e.message, 'warn'); }
}
async function loadLogs(){
  try {
    const r = await fetch(API + '/query_logs?limit=20');
    const data = await r.json();
    const logs = data.logs || [];
    const area = $('logs-area');
    if (!area) return;
    if (!logs.length) { area.textContent = '暂无查询日志'; return; }
    area.innerHTML = '<table class="table"><thead><tr><th>时间</th><th>租户</th><th>mode</th><th>query</th><th>延迟</th><th>命中</th><th>cache</th></tr></thead><tbody>'
      + logs.slice().reverse().map(l => {
        const ts = new Date(l.created_at*1000).toLocaleTimeString();
        const q = (l.query||'').slice(0,40);
        return `<tr><td class="mono">${ts}</td><td>${l.tenant_id}</td><td>${l.mode}</td><td>${q}</td><td class="mono">${l.latency_ms.toFixed(0)}ms</td><td>${l.retrieved_chunk_ids.length}</td><td>${l.cache_hit?'✓':''}</td></tr>`;
      }).join('') + '</tbody></table>';
  } catch (e) { toast('加载日志失败: ' + e.message, 'warn'); }
}

// 初始化
route();  // 立即执行
