"""调试浏览器端 JavaScript fetch 响应处理。"""
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()

    # 捕获控制台日志
    console_logs = []
    page.on('console', lambda msg: console_logs.append(f'{msg.type}: {msg.text}'))

    # 捕获网络请求
    requests_log = []
    page.on('request', lambda req: requests_log.append(f'-> {req.method} {req.url}'))
    page.on('response', lambda resp: requests_log.append(f'<- {resp.status} {resp.url}'))

    # 导航到检索调试页面
    print('导航到页面...')
    page.goto('http://localhost:8002#retrieve', timeout=60000)
    page.wait_for_load_state('networkidle')

    # 设置租户和查询
    print('设置租户和查询...')
    page.locator('#ret-tenant').fill('dureader')
    page.locator('#ret-query').fill('邓紫棋是谁')

    # 点击检索按钮
    print('点击检索按钮...')
    page.locator('button[onclick="runRetrieve()"]').click()

    # 等待网络请求完成
    print('等待网络请求...')
    page.wait_for_timeout(2000)

    # 再次等待确保 UI 更新
    page.wait_for_timeout(3000)

    # 检查 UI 状态
    trace_meta = page.locator('#ret-trace-meta').text_content()
    hits_meta = page.locator('#ret-hits-meta').text_content()
    chunks_count = page.locator('#ret-chunks li').count()

    print(f'\n=== UI 状态 ===')
    print(f'trace-meta: {trace_meta}')
    print(f'hits-meta: {hits_meta}')
    print(f'chunks count: {chunks_count}')

    # 打印控制台日志
    print(f'\n=== 控制台日志 ({len(console_logs)} 条) ===')
    for log in console_logs[-20:]:
        print(log)

    # 打印网络请求
    print(f'\n=== 网络请求 ({len(requests_log)} 条) ===')
    for req in requests_log[-10:]:
        print(req)

    # 截图
    page.screenshot(path='D:/project-ai-coder/standard-rag/debug_browser_fetch.png', full_page=True)
    print('\n截图保存到 debug_browser_fetch.png')

    browser.close()
