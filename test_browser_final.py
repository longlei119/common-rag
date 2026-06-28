from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()

    errors = []
    page.on('console', lambda msg: errors.append(msg.text) if msg.type == 'error' else None)

    page.goto('http://127.0.0.1:8001/#file-import')
    page.wait_for_load_state('networkidle')
    page.wait_for_timeout(2000)

    print('=== Browser Test ===')

    # Check active menu (avoid emoji)
    active_count = page.locator('.menu-item.active').count()
    print('Active menu found:', active_count > 0)

    # Check task rows
    rows = page.locator('#fi-tasks tbody tr:not(.empty)').count()
    print('Task rows:', rows)

    if rows > 0:
        # Click first task
        page.locator('#fi-tasks tbody tr:not(.empty) a.link').first.click()
        page.wait_for_timeout(1000)

        # Check progress panel
        panel = page.locator('#fi-progress-panel').is_visible()
        print('Progress panel visible:', panel)

        status = page.locator('#fi-status').text_content()
        print('Status:', status)

        processed = page.locator('#fi-processed').text_content()
        total = page.locator('#fi-total').text_content()
        print('Files:', processed, '/', total)

        chunks = page.locator('#fi-chunks').text_content()
        print('Chunks:', chunks)

        # Check file list
        files = page.locator('#fi-files tbody tr:not(.empty)').count()
        print('File rows:', files)

        # Check progress bar
        bar_width = page.locator('#fi-progress-bar').evaluate('el => el.style.width')
        print('Progress bar:', bar_width)

    print('Console errors:', len(errors))
    for e in errors:
        print('  Error:', e[:100])

    page.screenshot(path='browser_test_final.png', full_page=True)
    browser.close()
    print('=== Done ===')