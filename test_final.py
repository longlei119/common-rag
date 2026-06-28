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

    # fi-tasks 本身就是 tbody，不需要再选 tbody
    task_rows = page.locator('#fi-tasks tr').count()
    print('Task rows:', task_rows)

    # 检查 empty 类的行
    empty_rows = page.locator('#fi-tasks tr.empty').count()
    print('Empty rows:', empty_rows)

    data_rows = task_rows - empty_rows
    print('Data rows:', data_rows)

    if data_rows > 0:
        print('[PASS] Task list displays data')

        # 点击第一个任务链接
        first_link = page.locator('#fi-tasks tr a.link').first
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

            # 如果是已完成任务，检查文件列表
            page.wait_for_timeout(500)
            file_rows = page.locator('#fi-files tr').count()
            print('  File rows:', file_rows)

            if file_rows > 0:
                print('[PASS] File list displays')

        page.screenshot(path='browser_test_pass.png', full_page=True)
        print('Screenshot saved')

    else:
        print('[FAIL] No task data')
        page.screenshot(path='browser_test_fail.png')

    print('Console errors:', len(errors))
    for e in errors[:5]:
        print('  ', e[:60])

    browser.close()
    print('=== Done ===')