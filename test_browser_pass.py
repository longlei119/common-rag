from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()

    errors = []
    page.on('console', lambda msg: errors.append(msg.text) if msg.type == 'error' else None)

    page.goto('http://127.0.0.1:8001/#file-import')
    page.wait_for_load_state('networkidle')
    page.wait_for_timeout(3000)

    print('=== Browser Test Results ===')

    # 使用更精确的选择器
    all_rows = page.locator('#fi-tasks tbody tr').all()
    print('Total tbody rows:', len(all_rows))

    # 检查是否有 empty 类
    empty_rows = page.locator('#fi-tasks tbody tr.empty').count()
    print('Empty rows:', empty_rows)

    # 实际任务行
    task_rows = len(all_rows) - empty_rows
    print('Task data rows:', task_rows)

    if task_rows > 0:
        print('[PASS] Task list displays data')

        # 点击第一个任务链接
        first_link = page.locator('#fi-tasks tbody tr a.link').first
        first_link.click()
        page.wait_for_timeout(1500)

        # 检查进度面板
        panel = page.locator('#fi-progress-panel')
        if panel.is_visible():
            print('[PASS] Progress panel visible')

            status = page.locator('#fi-status').text_content()
            print('  Status:', status)

            processed = page.locator('#fi-processed').text_content()
            total = page.locator('#fi-total').text_content()
            print('  Files:', processed, '/', total)

            chunks = page.locator('#fi-chunks').text_content()
            print('  Chunks:', chunks)

            bar = page.locator('#fi-progress-bar').evaluate('el => el.style.width')
            print('  Progress bar:', bar)

            # 检查文件列表
            page.wait_for_timeout(500)
            file_rows = page.locator('#fi-files tbody tr').count()
            print('  File rows:', file_rows)

            if file_rows > 0:
                print('[PASS] File list displays data')

            # 如果是 PENDING 状态，点击开始按钮
            if status == 'PENDING':
                print('[INFO] Task is PENDING, clicking start...')
                page.locator('#fi-btn-start').click()
                page.wait_for_timeout(3000)
                status = page.locator('#fi-status').text_content()
                print('  New status:', status)

        page.screenshot(path='browser_test_pass.png', full_page=True)
        print('Screenshot saved: browser_test_pass.png')
    else:
        print('[FAIL] No task data displayed')
        page.screenshot(path='browser_test_fail.png', full_page=True)

    print('Console errors:', len(errors))
    for e in errors:
        print('  ', e[:80])

    browser.close()
    print('=== Test Complete ===')