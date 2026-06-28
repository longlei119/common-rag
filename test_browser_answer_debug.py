"""浏览器测试问答功能 - 捕获控制台错误。"""
from playwright.sync_api import sync_playwright
import json

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()

    # 捕获控制台日志
    console_logs = []
    page.on('console', lambda msg: console_logs.append(f'{msg.type}: {msg.text}'))

    # 捕获请求/响应
    requests_log = []
    def on_request(req):
        if '/answer' in req.url:
            requests_log.append({'type': 'request', 'url': req.url, 'post_data': req.post_data})

    def on_response(resp):
        if '/answer' in resp.url:
            try:
                requests_log.append({'type': 'response', 'status': resp.status, 'body': resp.text()[:500]})
            except Exception as e:
                requests_log.append({'type': 'response_error', 'error': str(e)})

    page.on('request', on_request)
    page.on('response', on_response)

    # 导航
    print('导航到页面...')
    page.goto('http://localhost:8002#retrieve', timeout=60000)
    page.wait_for_load_state('networkidle')

    # 设置参数
    print('设置参数...')
    page.locator('#ret-tenant').fill('dureader')
    page.locator('#ret-query').fill('test')

    # 点击问答按钮
    print('点击问答按钮...')
    page.locator('button[onclick="runAnswer()"]').click()

    # 等待
    print('等待 20 秒...')
    page.wait_for_timeout(20000)

    # 打印请求日志
    print('\n=== 请求日志 ===')
    for log in requests_log:
        print(json.dumps(log, indent=2, ensure_ascii=False))

    # 打印控制台日志
    print(f'\n=== 控制台日志 ({len(console_logs)} 条) ===')
    for log in console_logs[-10:]:
        print(log)

    # 检查 UI
    print(f'\n=== UI 状态 ===')
    trace_meta = page.locator('#ret-trace-meta').text_content()
    hits_meta = page.locator('#ret-hits-meta').text_content()
    ans_meta = page.locator('#ret-ans-meta').text_content()
    answer = page.locator('#ret-answer').text_content()

    print(f'trace-meta: {trace_meta}')
    print(f'hits-meta: {hits_meta}')
    print(f'ans-meta: {ans_meta}')
    print(f'answer: {answer[:200] if len(answer) > 200 else answer}')

    browser.close()