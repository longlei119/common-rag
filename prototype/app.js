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
