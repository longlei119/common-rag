"""捕获浏览器请求详情 - 增加等待时间。"""
from playwright.sync_api import sync_playwright
import json

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()

    # 捕获请求详情
    requests_details = []
    def on_request(req):
        if '/retrieve' in req.url:
            requests_details.append({
                'type': 'request',
                'url': req.url,
                'method': req.method,
                'post_data': req.post_data,
            })

    def on_response(resp):
        if '/retrieve' in resp.url:
            try:
                body = resp.text()
                requests_details.append({
                    'type': 'response',
                    'status': resp.status,
                    'body_preview': body[:500] if body else '(empty)',
                })
            except Exception as e:
                requests_details.append({'type': 'response_error', 'error': str(e)})

    page.on('request', on_request)
    page.on('response', on_response)

    # 导航
    print('导航到页面...')
    page.goto('http://localhost:8002#retrieve', timeout=60000)
    page.wait_for_load_state('networkidle')

    # 设置参数
    print('设置参数...')
    page.locator('#ret-tenant').fill('dureader')
    page.locator('#ret-query').fill('test')  # 使用简单英文

    # 点击检索
    print('点击检索按钮...')
    page.locator('button[onclick="runRetrieve()"]').click()

    # 等待更长时间
    print('等待 15 秒...')
    page.wait_for_timeout(15000)

    # 打印请求详情
    print('\n=== 请求详情 ===')
    for d in requests_details:
        print(json.dumps(d, indent=2, ensure_ascii=False))

    # 检查 UI
    print(f'\n=== UI 状态 ===')
    print(f'trace-meta: {page.locator("#ret-trace-meta").text_content()}')
    print(f'hits-meta: {page.locator("#ret-hits-meta").text_content()}')
    print(f'chunks count: {page.locator("#ret-chunks li").count()}')

    # 截图
    page.screenshot(path='D:/project-ai-coder/standard-rag/debug_final.png', full_page=True)
    print('\n截图保存到 debug_final.png')

    browser.close()