from playwright.sync_api import sync_playwright
import time

with sync_playwright() as p:
    # 使用非 headless 模式，方便观察
    browser = p.chromium.launch(headless=False, slow_mo=100)
    page = browser.new_page()

    # 导航到检索调试页面
    page.goto('http://localhost:8002#retrieve', timeout=60000)
    page.wait_for_load_state('networkidle')

    # 设置租户
    page.locator('#ret-tenant').fill('dureader')
    page.locator('#ret-query').fill('邓紫棋是谁')

    # 点击检索按钮
    print('点击检索按钮...')
    page.locator('button[onclick="runRetrieve()"]').click()

    # 等待 20 秒让用户观察
    print('等待 20 秒...')
    time.sleep(20)

    # 截图
    page.screenshot(path='D:/project-ai-coder/standard-rag/screenshot_headless_false.png', full_page=True)

    browser.close()