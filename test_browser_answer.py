"""浏览器测试问答功能。"""
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()

    # 导航
    print('导航到页面...')
    page.goto('http://localhost:8002#retrieve', timeout=60000)
    page.wait_for_load_state('networkidle')

    # 设置参数
    print('设置参数...')
    page.locator('#ret-tenant').fill('dureader')
    page.locator('#ret-query').fill('邓紫棋是谁')

    # 点击问答按钮
    print('点击问答按钮...')
    page.locator('button[onclick="runAnswer()"]').click()

    # 等待
    print('等待 15 秒...')
    page.wait_for_timeout(15000)

    # 检查 UI
    print(f'\n=== UI 状态 ===')
    trace_meta = page.locator('#ret-trace-meta').text_content()
    hits_meta = page.locator('#ret-hits-meta').text_content()
    ans_meta = page.locator('#ret-ans-meta').text_content()
    answer = page.locator('#ret-answer').text_content()
    chunks_count = page.locator('#ret-chunks li').count()

    print(f'trace-meta: {trace_meta}')
    print(f'hits-meta: {hits_meta}')
    print(f'ans-meta: {ans_meta}')
    print(f'chunks count: {chunks_count}')
    print(f'answer: {answer[:200] if len(answer) > 200 else answer}')

    # 截图
    page.screenshot(path='D:/project-ai-coder/standard-rag/final_answer_test.png', full_page=True)
    print('\n截图保存到 final_answer_test.png')

    browser.close()