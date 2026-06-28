from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()

    page.goto('http://localhost:8002#retrieve', timeout=60000)
    page.wait_for_load_state('networkidle')

    page.locator('#ret-tenant').fill('dureader')
    page.locator('#ret-query').fill('邓紫棋是谁')

    # 点击问答按钮
    page.locator('button[onclick="runAnswer()"]').click()
    page.wait_for_timeout(20000)

    trace = page.locator('#ret-trace-meta').text_content()
    hits = page.locator('#ret-hits-meta').text_content()
    ans_meta = page.locator('#ret-ans-meta').text_content()
    answer = page.locator('#ret-answer').text_content()

    print(f'trace: {trace}')
    print(f'hits: {hits}')
    print(f'ans_meta: {ans_meta}')
    print(f'answer: {answer[:100] if answer else "(空)"}')

    page.screenshot(path='D:/project-ai-coder/standard-rag/browser_result.png')
    browser.close()