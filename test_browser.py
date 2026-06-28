from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()

    # 导航到检索调试页面
    page.goto('http://localhost:8002#retrieve', timeout=60000)
    page.wait_for_load_state('networkidle')

    # 设置租户和查询
    page.locator('#ret-tenant').fill('dureader')
    page.locator('#ret-query').fill('邓紫棋是谁')

    # 点击检索按钮
    page.locator('button[onclick="runRetrieve()"]').click()

    # 等待足够长时间（Doubao API 需要 5-10 秒）
    page.wait_for_timeout(15000)

    # 截图
    page.screenshot(path='D:/project-ai-coder/standard-rag/final_browser_test.png')

    # 打印关键元素内容
    print('trace-meta:', page.locator('#ret-trace-meta').text_content())
    print('hits-meta:', page.locator('#ret-hits-meta').text_content())
    print('chunks count:', page.locator('#ret-chunks li').count())
    if page.locator('#ret-chunks li').count() > 0:
        print('first chunk:', page.locator('#ret-chunks li').first.text_content()[:200])

    browser.close()