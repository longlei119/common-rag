from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()

    # 捕获所有 console 消息
    messages = []
    page.on('console', lambda msg: messages.append(f'{msg.type}: {msg.text}'))

    page.goto('http://127.0.0.1:8001/#file-import')
    page.wait_for_load_state('networkidle')
    page.wait_for_timeout(3000)

    print('=== Console Messages ===')
    for m in messages:
        print(m)

    print('\n=== Network Requests ===')
    # 手动调用 API
    result = page.evaluate('''async () => {
        const r = await fetch('/api/file-import/tasks');
        return await r.text();
    }''')
    print('API response:', result[:200])

    print('\n=== DOM State ===')
    tasks_html = page.locator('#fi-tasks').inner_html()
    print('Tasks tbody HTML:', tasks_html[:300])

    tasks_meta = page.locator('#fi-tasks-meta').text_content()
    print('Tasks meta:', tasks_meta)

    page.screenshot(path='browser_debug.png', full_page=True)

    browser.close()