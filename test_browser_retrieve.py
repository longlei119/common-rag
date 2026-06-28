from playwright.sync_api import sync_playwright
import time

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()
    page.goto('http://localhost:8000')
    page.wait_for_load_state('networkidle')

    # 点击检索调试菜单
    page.click('a[data-page="retrieve"]')
    page.wait_for_timeout(1000)

    # 找到检索输入框
    query_input = page.locator('input[placeholder*="查询"]')
    query_input.fill('邓紫棋是谁')
    page.wait_for_timeout(500)

    # 点击检索按钮
    t0 = time.time()
    page.click('#page-retrieve .btn.primary')

    # 等待一段时间看结果
    page.wait_for_timeout(10000)
    elapsed = time.time() - t0

    # 截图结果
    page.screenshot(path='browser_retrieve_result.png')
    print(f"总耗时: {elapsed:.2f}s")

    # 查看页面内容
    content = page.content()
    # 查找是否有结果
    if 'ret-item' in content or 'chunk_id' in content:
        print("有结果")
    else:
        print("无结果")
        # 查看是否有错误
        if 'error' in content.lower() or '错误' in content:
            print("有错误")

    browser.close()