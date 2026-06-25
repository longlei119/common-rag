// 简单路由：hash 切换页面
const items = document.querySelectorAll('.menu-item');
const pages = document.querySelectorAll('.page');

function route() {
  const hash = (location.hash || '#dashboard').slice(1);
  items.forEach(a => a.classList.toggle('active', a.dataset.page === hash));
  pages.forEach(p => p.classList.toggle('active', p.id === 'page-' + hash));
}

items.forEach(a => a.addEventListener('click', () => {
  setTimeout(route, 0);
}));
window.addEventListener('hashchange', route);
route();

// Embedding provider 切换演示：选外网时启用 API Key
const embProvider = document.getElementById('emb-provider');
if (embProvider) {
  embProvider.addEventListener('change', () => {
    const isRemote = embProvider.value.startsWith('remote.');
    const keyInput = embProvider.closest('.card').querySelector('input[type="password"]');
    if (keyInput) {
      keyInput.disabled = !isRemote;
      keyInput.placeholder = isRemote ? '必填' : '外网 provider 时启用';
    }
  });
}

// 文档分块详情抽屉
const DOC_DATA = {
  '2024年报.pdf': {
    doc_id: 'doc_2024annual_001', mime: 'PDF (文本型)', size: '4.2 MB',
    tokens: '约 82,400 字 / 96,200 token', version: 'v3', hash: 'a3f1...c92e',
    chunker: '段落递归 + 表格整块（PDF 文本型）', cs: '512 / 64',
    qscore: '0.86', acl: 'team_finance, team_eng', chunks_count: 342,
    chunks: [
      { id: 'c_0001', parent: null, section: '封面', tokens: 86, content: 'A 公司 2024 年度报告\n股票代码：600000\n披露日期：2025-03-28' },
      { id: 'c_0002', parent: 'c_0001', section: '封面 / 公司信息', tokens: 412, content: 'A 股份有限公司（以下简称"公司"或"本公司"）成立于 1998 年，注册资本 50 亿元人民币，主营业务涵盖新能源动力电池研发、生产与销售……' },
      { id: 'c_0003', parent: null, section: '第一节 重要提示', tokens: 96, content: '本公司董事会、监事会及董事、监事、高级管理人员保证年度报告内容的真实、准确、完整，不存在虚假记载、误导性陈述或重大遗漏。' },
      { id: 'c_0004', parent: 'c_0003', section: '第一节 / 经营情况', tokens: 488, content: '2024 年公司实现营业收入 1,250 亿元，同比增长 8.3%；归属于上市公司股东的净利润 96 亿元，同比增长 12.1%。毛利率 22.4%，较上年提升 1.2 个百分点……' },
      { id: 'c_0005', parent: 'c_0003', section: '第一节 / 主营业务', tokens: 502, content: '主营业务分产品看：动力电池系统收入 980 亿元，占比 78.4%；储能系统收入 180 亿元，占比 14.4%；电池材料及其他 90 亿元，占比 7.2%……' },
      { id: 'c_0006', parent: null, section: '第二节 财务报表 · 利润表', tokens: 0, content: '[表格块] 利润表（合并）\n| 项目 | 2024 | 2023 | 同比 |\n| 营业收入 | 1,250 | 1,154 | +8.3% |\n| 营业成本 | 970 | 912 | +6.4% |\n| 毛利率 | 22.4% | 21.0% | +1.2pt |', isTable: true },
      { id: 'c_0007', parent: 'c_0006', section: '第二节 / 利润表注释', tokens: 356, content: '营业收入同比上升主要受益于动力电池出货量增长 21.8%，部分被单价下降 11% 抵消……' },
      { id: 'c_0008', parent: null, section: '第三节 供应商与客户', tokens: 470, content: '前五大供应商采购额合计 280 亿元，占采购总额 38.2%；前五大客户销售额合计 410 亿元，占营收 32.8%。第一大供应商为宁德时代，采购额 96 亿元……' }
    ]
  },
  '合同模板.docx': {
    doc_id: 'doc_contract_tpl_v2', mime: 'Word (.docx)', size: '120 KB',
    tokens: '约 14,200 字 / 16,800 token', version: 'v2', hash: '7b2d...4f81',
    chunker: '结构感知（标题样式优先）+ 递归', cs: '512 / 64',
    qscore: '0.92', acl: 'team_legal, team_eng', chunks_count: 58,
    chunks: [
      { id: 'c_0001', parent: null, section: '一、合同主体', tokens: 220, content: '甲方：___（以下简称"甲方"）\n乙方：___（以下简称"乙方"）\n签订地点：___\n签订日期：___' },
      { id: 'c_0002', parent: null, section: '二、合同标的', tokens: 380, content: '甲方向乙方采购 ___ 设备/服务，具体规格、数量、价格详见附件一《产品清单》……' },
      { id: 'c_0003', parent: null, section: '十二、违约责任', tokens: 462, content: '12.1 任何一方未按本合同约定履行义务的，应向守约方支付违约金，违约金为合同总金额的 15%。\n12.2 逾期付款的，每逾期一日按应付金额的 0.05% 支付滞纳金……\n12.3 乙方交付产品不符合质量标准的，应在 7 日内免费更换或修复……' },
      { id: 'c_0004', parent: 'c_0003', section: '十二 / 损害赔偿', tokens: 318, content: '12.4 违约金不足以弥补守约方损失的，违约方还应赔偿守约方实际损失，包括但不限于直接损失、合理律师费、诉讼费……' },
      { id: 'c_0005', parent: null, section: '十三、争议解决', tokens: 286, content: '本合同适用中华人民共和国法律。因本合同引起的或与本合同有关的任何争议，双方应友好协商解决；协商不成的，提交甲方所在地有管辖权的人民法院诉讼解决。' }
    ]
  },
  'core/service.py': {
    doc_id: 'doc_code_service_py', mime: 'Python (代码)', size: '38 KB',
    tokens: '约 1,800 行 / 6,200 token', version: 'v1', hash: 'f08c...a21b',
    chunker: 'AST 切分（函数/类粒度，保留 import 与签名）', cs: '— / —',
    qscore: '0.95', acl: 'team_eng', chunks_count: 42,
    chunks: [
      { id: 'c_0001', parent: null, section: 'imports', tokens: 88, content: 'from fastapi import FastAPI, HTTPException\nfrom typing import Optional\nfrom pydantic import BaseModel\nimport logging' },
      { id: 'c_0002', parent: null, section: 'class UserService', tokens: 412, content: 'class UserService:\n    """用户服务：登录、注册、权限校验。"""\n\n    def __init__(self, repo: UserRepo):\n        self.repo = repo' },
      { id: 'c_0003', parent: 'c_0002', section: 'UserService.login', tokens: 386, content: '    def login(self, username: str, password: str) -> Token:\n        """登录并返回 token。失败抛 AuthenticationError。"""\n        user = self.repo.find_by_username(username)\n        if not user or not verify_password(password, user.password_hash):\n            raise AuthenticationError("用户名或密码错误")\n        return self._issue_token(user)' },
      { id: 'c_0004', parent: 'c_0002', section: 'UserService._issue_token', tokens: 224, content: '    def _issue_token(self, user: User) -> Token:\n        payload = {"sub": user.id, "exp": datetime.utcnow() + timedelta(hours=8)}\n        return Token(access_token=jwt.encode(payload, SECRET, algorithm="HS256"))' },
      { id: 'c_0005', parent: null, section: 'class AuthenticationError', tokens: 64, content: 'class AuthenticationError(Exception):\n    """认证失败。"""\n    pass' }
    ]
  },
  '财报数据.xlsx': {
    doc_id: 'doc_xlsx_finance_q4', mime: 'Excel (.xlsx)', size: '880 KB',
    tokens: '约 6,800 单元格 / 18,200 token', version: 'v1', hash: '9e47...3c0d',
    chunker: '行块（带表头，按 sheet 切分）', cs: '— / —',
    qscore: '0.71', acl: 'team_finance', chunks_count: 120,
    chunks: [
      { id: 'c_0001', parent: null, section: 'Sheet1: 营收 · 表头', tokens: 48, content: 'Sheet: 营收明细\n| 月份 | 产品线 | 营收(亿) | 同比 |' },
      { id: 'c_0002', parent: 'c_0001', section: 'Sheet1: 营收 · 行块 1-50', tokens: 380, content: '| 2024-01 | 动力电池 | 78.2 | +9.1% |\n| 2024-01 | 储能系统 | 14.5 | +22.4% |\n| 2024-02 | 动力电池 | 80.1 | +8.6% |\n…（共 50 行）', isTable: true },
      { id: 'c_0003', parent: 'c_0001', section: 'Sheet1: 营收 · 行块 51-100', tokens: 372, content: '| 2024-03 | 动力电池 | 82.4 | +10.2% |\n…（共 50 行）', isTable: true },
      { id: 'c_0004', parent: null, section: 'Sheet2: 利润 · 表头', tokens: 56, content: 'Sheet: 利润明细\n| 月份 | 产品线 | 毛利率 | 净利率 |' }
    ]
  },
  'spec.md': {
    doc_id: 'doc_md_spec', mime: 'Markdown', size: '22 KB',
    tokens: '约 8,600 字 / 10,200 token', version: 'v1', hash: '2ad6...771c',
    chunker: '结构感知（标题树 H1/H2/H3）', cs: '512 / 64',
    qscore: '0.94', acl: 'team_eng', chunks_count: 34,
    chunks: [
      { id: 'c_0001', parent: null, section: '# 项目概述', tokens: 286, content: '# 项目概述\n\nstandard-rag 是一个可复用、可嵌入的 Python RAG 库……' },
      { id: 'c_0002', parent: null, section: '## 架构', tokens: 312, content: '## 架构\n\n基于 LlamaIndex 薄封装，对外暴露统一 RAGClient……' },
      { id: 'c_0003', parent: 'c_0002', section: '## 架构 / 模块切分', tokens: 468, content: '### 模块切分\n\nloaders / chunkers / embedders / stores / retrieval / agents / ingest / evaluate……' },
      { id: 'c_0004', parent: null, section: '## 双模式 RAG', tokens: 392, content: '## 双模式 RAG\n\n默认 Advanced RAG（查询改写 + 混合检索 + Rerank），Adaptive Router 自动判定是否升级 Agentic……' }
    ]
  }
};

const drawer = document.getElementById('doc-drawer');
const ddFilter = document.getElementById('dd-filter');
const ddSort = document.getElementById('dd-sort');
const ddParents = document.getElementById('dd-parents');
const ddContent = document.getElementById('dd-content');
let currentDoc = null;

function openDocDrawer(name) {
  const doc = DOC_DATA[name];
  if (!doc) return;
  currentDoc = doc;
  document.getElementById('dd-title').textContent = name;
  document.getElementById('dd-sub').textContent = `${doc.doc_id} · ${doc.version}`;
  document.getElementById('dd-docid').textContent = doc.doc_id;
  document.getElementById('dd-mime').textContent = doc.mime;
  document.getElementById('dd-size').textContent = doc.size;
  document.getElementById('dd-tokens').textContent = doc.tokens;
  document.getElementById('dd-version').textContent = doc.version;
  document.getElementById('dd-hash').textContent = doc.hash;
  document.getElementById('dd-chunker').textContent = doc.chunker;
  document.getElementById('dd-cs').textContent = doc.cs;
  document.getElementById('dd-qscore').textContent = doc.qscore;
  document.getElementById('dd-acl').textContent = doc.acl;
  document.getElementById('dd-chunks-count').textContent = doc.chunks_count;

  const parentIds = new Set(doc.chunks.filter(c => c.parent === null).map(c => c.id));
  const parents = doc.chunks.filter(c => c.parent === null).length;
  const children = doc.chunks.length - parents;
  const totalTok = doc.chunks.reduce((s, c) => s + (c.tokens || 0), 0);
  document.getElementById('dd-n-parent').textContent = parents;
  document.getElementById('dd-n-child').textContent = children;
  document.getElementById('dd-avg-tok').textContent = Math.round(totalTok / doc.chunks.length);
  document.getElementById('dd-sum-tok').textContent = totalTok;

  renderChunks();
  drawer.classList.add('open');
}

function renderChunks() {
  if (!currentDoc) return;
  const doc = currentDoc;
  let list = doc.chunks.slice();

  // 过滤
  const q = (ddFilter.value || '').trim().toLowerCase();
  if (q) {
    list = list.filter(c =>
      (c.content || '').toLowerCase().includes(q) ||
      (c.section || '').toLowerCase().includes(q) ||
      (c.id || '').toLowerCase().includes(q)
    );
  }
  // 仅父块
  if (ddParents.checked) list = list.filter(c => c.parent === null);

  // 排序
  if (ddSort.value === 'tokens') list.sort((a, b) => (b.tokens || 0) - (a.tokens || 0));
  else if (ddSort.value === 'section') list.sort((a, b) => (a.section || '').localeCompare(b.section || ''));
  // order 保持原序

  const container = document.getElementById('dd-chunks');
  if (!list.length) {
    container.innerHTML = '<div class="dd-empty">无匹配 chunk</div>';
    return;
  }
  container.innerHTML = list.map(c => {
    const isParent = c.parent === null;
    const cls = ['dd-chunk', isParent ? 'parent' : 'child'];
    if (!ddContent.checked) cls.push('collapsed');
    const tags = [
      isParent ? '<span class="dd-ch-tag parent-tag">PARENT</span>' : '<span class="dd-ch-tag">CHILD</span>',
      c.isTable ? '<span class="dd-ch-tag" style="background:rgba(245,166,35,0.15);color:var(--warn)">TABLE</span>' : ''
    ].join('');
    return `<div class="${cls.join(' ')}">
      <div class="dd-ch-head">
        <span class="dd-ch-id">${c.id}</span>
        ${tags}
        <span class="dd-ch-section">${c.section || ''}</span>
        <span class="dd-ch-tokens">${c.tokens || 0} tok</span>
      </div>
      <div class="dd-ch-body">${escapeHtml(c.content || '')}</div>
      ${ddContent.checked ? `<span class="dd-ch-expand" data-toggle>收起</span>` : `<span class="dd-ch-expand" data-toggle>展开</span>`}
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

function escapeHtml(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

document.querySelectorAll('[data-doc]').forEach(a => {
  a.addEventListener('click', e => {
    e.preventDefault();
    openDocDrawer(a.dataset.doc);
  });
});
drawer.querySelectorAll('[data-close]').forEach(el => {
  el.addEventListener('click', () => drawer.classList.remove('open'));
});
ddFilter.addEventListener('input', renderChunks);
ddSort.addEventListener('change', renderChunks);
ddParents.addEventListener('change', renderChunks);
ddContent.addEventListener('change', renderChunks);
