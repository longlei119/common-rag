"""测试文件入库页面功能 - 检查 DOM 内容。"""

from playwright.sync_api import sync_playwright

def test_file_import_page():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        # 导航到文件入库页面
        page.goto('http://127.0.0.1:8001/#file-import')
        page.wait_for_load_state('networkidle')
        page.wait_for_timeout(2000)  # 等待数据加载

        # 检查任务列表 DOM
        print("=== Task table HTML ===")
        tasks_table = page.locator('#fi-tasks')
        html = tasks_table.inner_html()
        print(html[:500])

        print("\n=== Task rows ===")
        rows = page.locator('#fi-tasks tbody tr').all()
        print(f"Row count: {len(rows)}")
        for i, row in enumerate(rows):
            print(f"Row {i}: {row.text_content()}")

        print("\n=== Check fi-tasks-meta ===")
        meta = page.locator('#fi-tasks-meta')
        print(f"Content: {meta.text_content()}")

        # 截图
        page.screenshot(path='D:/project-ai-coder/standard-rag/file_import_dom_check.png', full_page=True)
        print("\nScreenshot saved")

        browser.close()

if __name__ == '__main__':
    test_file_import_page()