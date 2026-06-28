from playwright.sync_api import sync_playwright
import time

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()

    errors = []
    page.on('console', lambda msg: errors.append(msg.text) if msg.type == 'error' else None)

    page.goto('http://127.0.0.1:8001/#file-import')
    page.wait_for_load_state('networkidle')
    page.wait_for_timeout(2000)

    print('=== Browser Test ===')

    # Check task rows (should have 2 tasks now)
    rows = page.locator('#fi-tasks tbody tr:not(.empty)').count()
    print('Task rows:', rows)

    if rows > 0:
        print('[PASS] Task list loaded')

        # Click first task to view details
        page.locator('#fi-tasks tbody tr:not(.empty) a.link').first.click()
        page.wait_for_timeout(1500)

        # Check progress panel
        panel_visible = page.locator('#fi-progress-panel').is_visible()
        print('Progress panel visible:', panel_visible)

        if panel_visible:
            status = page.locator('#fi-status').text_content()
            processed = page.locator('#fi-processed').text_content()
            total = page.locator('#fi-total').text_content()
            chunks = page.locator('#fi-chunks').text_content()
            bar_width = page.locator('#fi-progress-bar').evaluate('el => el.style.width')

            print('Status:', status)
            print('Files:', processed, '/', total)
            print('Chunks:', chunks)
            print('Progress bar:', bar_width)

            # Check file list
            files = page.locator('#fi-files tbody tr:not(.empty)').count()
            print('File rows:', files)

            if files > 0:
                print('[PASS] File list loaded')
            else:
                print('[WARN] No files shown')

            # Screenshot
            page.screenshot(path='browser_pass_result.png', full_page=True)
            print('Screenshot saved')

    else:
        print('[FAIL] No tasks shown')
        page.screenshot(path='browser_fail_result.png', full_page=True)

    print('Console errors:', len(errors))
    for e in errors:
        print('  ', e[:80])

    browser.close()
    print('=== Done ===')