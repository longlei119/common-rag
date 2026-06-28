from playwright.sync_api import sync_playwright
import time

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)  # 显示浏览器以便观察
    page = browser.new_page()

    errors = []
    page.on('console', lambda msg: errors.append(msg.text) if msg.type == 'error' else None)

    page.goto('http://127.0.0.1:8001/#file-import')
    page.wait_for_load_state('networkidle')
    page.wait_for_timeout(1000)

    print('=== Step 1: Check initial state ===')
    rows = page.locator('#fi-tasks tbody tr:not(.empty)').count()
    print('Task rows before:', rows)

    # 填写表单创建新任务
    print('=== Step 2: Create new task ===')

    # 先清空再填写扫描路径
    scan_input = page.locator('#fi-scan-path')
    scan_input.click()
    scan_input.fill('')
    scan_input.type('D:/project-ai-coder/standard-rag/docs', delay=50)
    page.wait_for_timeout(300)

    # 验证输入值
    actual_value = scan_input.input_value()
    print('Scan path value:', actual_value)

    # 点击创建任务按钮
    page.locator('button:has-text("创建任务")').click()
    page.wait_for_timeout(2000)

    # 检查 toast 提示
    toast = page.locator('#toast')
    if toast.is_visible():
        toast_text = toast.text_content()
        print('Toast:', toast_text)

    # 刷新任务列表
    page.wait_for_timeout(1000)
    rows = page.locator('#fi-tasks tbody tr:not(.empty)').count()
    print('Task rows after create:', rows)

    if rows > 0:
        print('=== Step 3: View task details ===')

        # 点击任务查看详情
        page.locator('#fi-tasks tbody tr:not(.empty) a.link').first.click()
        page.wait_for_timeout(1500)

        # 检查进度面板
        panel_visible = page.locator('#fi-progress-panel').is_visible()
        print('Progress panel visible:', panel_visible)

        if panel_visible:
            status = page.locator('#fi-status').text_content()
            print('Status:', status)

            # 截图
            page.screenshot(path='browser_test_task_created.png')
            print('Screenshot saved')

            # 点击开始入库
            start_btn = page.locator('#fi-btn-start')
            if start_btn.is_visible():
                print('=== Step 4: Start task ===')
                start_btn.click()
                page.wait_for_timeout(3000)

                # 检查状态变化
                status = page.locator('#fi-status').text_content()
                print('Status after start:', status)

                # 等待任务完成（最多60秒）
                print('=== Step 5: Wait for completion ===')
                for i in range(30):
                    page.wait_for_timeout(2000)
                    status = page.locator('#fi-status').text_content()
                    processed = page.locator('#fi-processed').text_content()
                    total = page.locator('#fi-total').text_content()

                    print(f'Progress: {processed}/{total}, Status: {status}')

                    if status == 'COMPLETED' or status == 'FAILED':
                        break

                # 最终截图
                page.screenshot(path='browser_test_final_result.png', full_page=True)

                # 检查文件列表
                files = page.locator('#fi-files tbody tr:not(.empty)').count()
                print('File rows:', files)

                # 检查进度条
                bar_width = page.locator('#fi-progress-bar').evaluate('el => el.style.width')
                print('Progress bar:', bar_width)

                chunks = page.locator('#fi-chunks').text_content()
                print('Total chunks:', chunks)

    print('=== Console errors ===')
    print('Count:', len(errors))
    for e in errors:
        print('  ', e[:100])

    browser.close()
    print('=== Test Complete ===')