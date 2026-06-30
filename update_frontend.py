
# Read the full content first
with open(r'D:\project\common-rag\standard_rag\server\static\index.html', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Update the docs table to add chunking strategy column
old_docs_table_header = '''        <thead><tr><th>文档名称</th><th>来源</th><th>类型</th><th>租户</th><th>更新时间</th><th>操作</th></tr></thead>'''
new_docs_table_header = '''        <thead><tr><th>文档名称</th><th>来源</th><th>类型</th><th>租户</th><th>分块策略</th><th>更新时间</th><th>操作</th></tr></thead>'''

# Update the row rendering in refreshDocs() function
# We need to find the right place and modify it
old_row_render = '''    $('ingest-docs').innerHTML = docs.map(d => {
    // 从 source 提取文件名
    const fileName = d.source ? d.source.split('/').pop().split('\\').pop() : d.doc_id;
    // 从 mime 提取类型
    const fileType = d.mime ? d.mime.split('/').pop() : '—';
    // 格式化时间
    const updateTime = d.updated_at ? d.updated_at.split('T')[0] : '—';
    return `<tr>
      <td>${esc(fileName)}</td>
      <td class="muted small" title="${esc(d.source||'')}">${esc((d.source||'').slice(0,40))}${(d.source||'').length>40?'...':''}</td>
      <td>${esc(fileType)}</td>
      <td>${esc(d.tenant_id)}</td>
      <td>${updateTime}</td>
      <td><button class="link" onclick="openDocDrawer('${esc(d.doc_id)}')">详情</button> <button class="link" onclick="deleteDoc('${esc(d.doc_id)}')">删除</button></td>
    </tr>`;
  }).join('');'''

new_row_render = '''    $('ingest-docs').innerHTML = docs.map(d => {
    // 从 source 提取文件名
    const fileName = d.source ? d.source.split('/').pop().split('\\').pop() : d.doc_id;
    // 从 mime 提取类型
    const fileType = d.mime ? d.mime.split('/').pop() : '—';
    // 格式化时间
    const updateTime = d.updated_at ? d.updated_at.split('T')[0] : '—';
    // 获取分块策略
    const chunkingStrategy = d.chunking_strategy || (d.meta && d.meta.chunking_strategy) || '—';
    return `<tr>
      <td>${esc(fileName)}</td>
      <td class="muted small" title="${esc(d.source||'')}">${esc((d.source||'').slice(0,40))}${(d.source||'').length>40?'...':''}</td>
      <td>${esc(fileType)}</td>
      <td>${esc(d.tenant_id)}</td>
      <td class="muted small">${esc(chunkingStrategy)}</td>
      <td>${updateTime}</td>
      <td><button class="link" onclick="openDocDrawer('${esc(d.doc_id)}')">详情</button> <button class="link" onclick="deleteDoc('${esc(d.doc_id)}')">删除</button></td>
    </tr>`;
  }).join('');'''

# 2. Update the task progress display to show duration info
old_progress_info = '''          <div id="fi-progress-panel" style="display:none">
            <div class="form-row">
              <label>当前状态</label>
              <span id="fi-status" class="tag">—</span>
              <label style="margin-left:20px">当前文件</label>
              <span id="fi-current-file" class="muted">—</span>
            </div>
            <div style="background:var(--bg-2);border-radius:6px;height:24px;overflow:hidden;margin:12px 0">
              <div id="fi-progress-bar" style="height:100%;background:var(--primary);width:0%;transition:width 0.3s"></div>
            </div>
            <div class="form-row">
              <label>已处理</label>
              <span id="fi-processed">0</span> / <span id="fi-total">0</span> 文件
              <span style="margin-left:20px">总分块：<span id="fi-chunks">0</span></span>
              <span id="fi-error" class="muted" style="margin-left:20px"></span>
            </div>'''

new_progress_info = '''          <div id="fi-progress-panel" style="display:none">
            <div class="form-row">
              <label>当前状态</label>
              <span id="fi-status" class="tag">—</span>
              <label style="margin-left:20px">当前文件</label>
              <span id="fi-current-file" class="muted">—</span>
            </div>
            <div style="background:var(--bg-2);border-radius:6px;height:24px;overflow:hidden;margin:12px 0">
              <div id="fi-progress-bar" style="height:100%;background:var(--primary);width:0%;transition:width 0.3s"></div>
            </div>
            <div class="form-row">
              <label>已处理</label>
              <span id="fi-processed">0</span> / <span id="fi-total">0</span> 文件
              <span style="margin-left:20px">总分块：<span id="fi-chunks">0</span></span>
              <span id="fi-duration" class="muted" style="margin-left:20px"></span>
              <span id="fi-error" class="muted" style="margin-left:20px"></span>
            </div>'''

# 3. Update the tasks table to show duration
old_tasks_table_header = '''          <thead><tr><th>任务名称</th><th>状态</th><th>进度</th><th>文件数</th><th>分块数</th><th>操作</th></tr></thead>'''
new_tasks_table_header = '''          <thead><tr><th>任务名称</th><th>状态</th><th>进度</th><th>文件数</th><th>分块数</th><th>耗时</th><th>操作</th></tr></thead>'''

old_tasks_row_render = '''  $('fi-tasks').innerHTML = tasks.map(t => {
    const statusClass = t.status === 'COMPLETED' ? 'ok' : (t.status === 'FAILED' ? 'warn' : (t.status === 'RUNNING' ? 'run' : ''));
    const progress = t.total_files ? Math.round(t.processed_files / t.total_files * 100) : 0;
    return `<tr>
      <td><a class="link" onclick="selectImportTask(${t.id})">${esc(t.task_name)}</a></td>
      <td><span class="tag ${statusClass}">${t.status}</span></td>
      <td><div class="bar"><span style="width:${progress}%"></span></div> ${progress}%</td>
      <td>${t.processed_files}/${t.total_files}</td>
      <td>${t.total_chunks}</td>
      <td><button class="link" onclick="selectImportTask(${t.id})">详情</button></td>
    </tr>`;
  }).join('');'''

new_tasks_row_render = '''  $('fi-tasks').innerHTML = tasks.map(t => {
    const statusClass = t.status === 'COMPLETED' ? 'ok' : (t.status === 'FAILED' ? 'warn' : (t.status === 'RUNNING' ? 'run' : ''));
    const progress = t.total_files ? Math.round(t.processed_files / t.total_files * 100) : 0;
    // 格式化耗时
    let durationText = '—';
    if (t.duration_ms) {
      const ms = t.duration_ms;
      if (ms < 1000) {
        durationText = `${ms}ms`;
      } else if (ms < 60000) {
        durationText = `${(ms / 1000).toFixed(1)}s`;
      } else {
        durationText = `${(ms / 60000).toFixed(1)}min`;
      }
    }
    return `<tr>
      <td><a class="link" onclick="selectImportTask(${t.id})">${esc(t.task_name)}</a></td>
      <td><span class="tag ${statusClass}">${t.status}</span></td>
      <td><div class="bar"><span style="width:${progress}%"></span></div> ${progress}%</td>
      <td>${t.processed_files}/${t.total_files}</td>
      <td>${t.total_chunks}</td>
      <td class="muted small">${esc(durationText)}</td>
      <td><button class="link" onclick="selectImportTask(${t.id})">详情</button></td>
    </tr>`;
  }).join('');'''

# 4. Update the loadImportProgress() function to display duration
old_load_progress_body = '''  $('fi-error').textContent = p.errorMessage || '';

  // 按钮状态
  const isRunning = p.status === 'RUNNING';
  const isPaused = p.status === 'PAUSED';
  const isPending = p.status === 'PENDING';
  const isCompleted = p.status === 'COMPLETED' || p.status === 'FAILED';'''

new_load_progress_body = '''  $('fi-error').textContent = p.errorMessage || '';

  // 显示耗时信息
  let durationText = '';
  if (p.durationMs) {
    const ms = p.durationMs;
    if (ms < 1000) {
      durationText = `耗时：${ms}ms`;
    } else if (ms < 60000) {
      durationText = `耗时：${(ms / 1000).toFixed(1)}s`;
    } else {
      durationText = `耗时：${(ms / 60000).toFixed(1)}min`;
    }
  } else if (p.startTime && p.status === 'RUNNING') {
    // 计算正在运行的任务已用时间
    const start = new Date(p.startTime);
    const now = new Date();
    const elapsed = now - start;
    if (elapsed < 1000) {
      durationText = `已运行：${elapsed}ms`;
    } else if (elapsed < 60000) {
      durationText = `已运行：${(elapsed / 1000).toFixed(1)}s`;
    } else {
      durationText = `已运行：${(elapsed / 60000).toFixed(1)}min`;
    }
  }
  $('fi-duration').textContent = durationText;

  // 按钮状态
  const isRunning = p.status === 'RUNNING';
  const isPaused = p.status === 'PAUSED';
  const isPending = p.status === 'PENDING';
  const isCompleted = p.status === 'COMPLETED' || p.status === 'FAILED';'''

# 5. Update the doc details drawer to show chunking strategy
old_doc_meta = '''      <div class="dd-meta">
        <div class="dd-meta-row"><span class="dd-k">doc_id</span><span class="dd-v mono" id="dd-docid">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">租户</span><span class="dd-v" id="dd-tenant">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">来源</span><span class="dd-v" id="dd-source">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">访问组</span><span class="dd-v" id="dd-acl">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">Chunks</span><span class="dd-v" id="dd-chunks-count">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">meta</span><span class="dd-v mono" id="dd-meta">—</span></div>
      </div>'''

new_doc_meta = '''      <div class="dd-meta">
        <div class="dd-meta-row"><span class="dd-k">doc_id</span><span class="dd-v mono" id="dd-docid">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">租户</span><span class="dd-v" id="dd-tenant">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">来源</span><span class="dd-v" id="dd-source">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">访问组</span><span class="dd-v" id="dd-acl">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">Chunks</span><span class="dd-v" id="dd-chunks-count">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">分块策略</span><span class="dd-v" id="dd-chunking-strategy">—</span></div>
        <div class="dd-meta-row"><span class="dd-k">meta</span><span class="dd-v mono" id="dd-meta">—</span></div>
      </div>'''

# Update the openDocDrawer function to set chunking strategy
old_open_doc_drawer = '''  $('dd-chunks-count').textContent = doc.chunk_count;
  $('dd-meta').textContent = JSON.stringify(doc.meta||{});
  renderChunks();
  $('doc-drawer').classList.add('open');'''

new_open_doc_drawer = '''  $('dd-chunks-count').textContent = doc.chunk_count;
  $('dd-meta').textContent = JSON.stringify(doc.meta||{});
  const chunkingStrategy = doc.chunking_strategy || (doc.meta && doc.meta.chunking_strategy) || '—';
  $('dd-chunking-strategy').textContent = chunkingStrategy;
  renderChunks();
  $('doc-drawer').classList.add('open');'''

# Now apply all the changes
result = content
result = result.replace(old_docs_table_header, new_docs_table_header)
result = result.replace(old_row_render, new_row_render)
result = result.replace(old_progress_info, new_progress_info)
result = result.replace(old_tasks_table_header, new_tasks_table_header)
result = result.replace(old_tasks_row_render, new_tasks_row_render)
result = result.replace(old_load_progress_body, new_load_progress_body)
result = result.replace(old_doc_meta, new_doc_meta)
result = result.replace(old_open_doc_drawer, new_open_doc_drawer)

# Write back
with open(r'D:\project\common-rag\standard_rag\server\static\index.html', 'w', encoding='utf-8') as f:
    f.write(result)

print("Frontend updated successfully!")
