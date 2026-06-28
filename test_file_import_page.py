"""测试文件入库页面功能。"""

from playwright.sync_api import sync_playwright
import time

def test_file_import_page():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        # 监听 console 错误
        console_errors = []
        page.on("console", lambda msg:
            console_errors.append(msg.text) if msg.type == "error" else None
        )

        # 导航到文件入库页面
        page.goto('http://127.0.0.1:8001/#file-import')
        page.wait_for_load_state('networkidle')

        # 截图查看初始状态
        page.screenshot(path='D:/project-ai-coder/standard-rag/file_import_page_initial.png')
        print("Screenshot saved: file_import_page_initial.png")

        # 检查页面元素存在
        print("\n=== Check page elements ===")

        # 检查任务列表表格
        tasks_table = page.locator('#fi-tasks')
        if tasks_table.count() > 0:
            print("[OK] Task table exists")
            # 获取表格内容
            rows = tasks_table.locator('tr').all()
            print(f"  Row count: {len(rows)}")
        else:
            print("[FAIL] Task table missing")

        # 检查新建任务表单
        form_elements = [
            ('任务名称输入框', '#fi-task-name'),
            ('扫描路径输入框', '#fi-scan-path'),
            ('集合名称输入框', '#fi-collection'),
            ('向量维度输入框', '#fi-dimension'),
            ('分块大小输入框', '#fi-chunk-size'),
            ('分块重叠输入框', '#fi-chunk-overlap'),
            ('索引类型下拉框', '#fi-index-type'),
            ('创建任务按钮', 'button:has-text("创建任务")'),
        ]

        for name, selector in form_elements:
            el = page.locator(selector)
            if el.count() > 0:
                print(f"[OK] {name} exists")
            else:
                print(f"[FAIL] {name} missing")

        # 检查已完成任务是否显示
        print("\n=== Check completed task ===")
        task_row = page.locator('#fi-tasks tbody tr').first
        if task_row.count() > 0:
            task_text = task_row.text_content()
            print(f"Task row content: {task_text}")

            # 点击任务查看详情
            task_link = task_row.locator('a.link, button.link')
            if task_link.count() > 0:
                print("Click task to view details...")
                task_link.click()
                page.wait_for_timeout(1000)
                page.screenshot(path='D:/project-ai-coder/standard-rag/file_import_task_detail.png')
                print("Screenshot saved: file_import_task_detail.png")

                # 检查进度面板
                progress_panel = page.locator('#fi-progress-panel')
                if progress_panel.is_visible():
                    print("[OK] Progress panel visible")

                    # 检查进度信息
                    status = page.locator('#fi-status').text_content()
                    processed = page.locator('#fi-processed').text_content()
                    total = page.locator('#fi-total').text_content()
                    chunks = page.locator('#fi-chunks').text_content()
                    print(f"  Status: {status}")
                    print(f"  Progress: {processed}/{total} files")
                    print(f"  Total chunks: {chunks}")

                    # 检查进度条
                    progress_bar = page.locator('#fi-progress-bar')
                    bar_width = progress_bar.evaluate('el => el.style.width')
                    print(f"  Progress bar width: {bar_width}")
                else:
                    print("[FAIL] Progress panel not visible")

                # 检查文件列表
                page.wait_for_timeout(500)
                files_table = page.locator('#fi-files tbody tr')
                file_count = files_table.count()
                print(f"[OK] File list shows {file_count} files")

                # 检查每个文件状态
                for i in range(min(file_count, 4)):
                    file_row = files_table.nth(i)
                    file_text = file_row.text_content()
                    print(f"  File {i+1}: {file_text[:80]}...")

        # 检查 Console 错误
        print("\n=== Console errors ===")
        if console_errors:
            print(f"Found {len(console_errors)} errors:")
            for err in console_errors:
                print(f"  - {err}")
        else:
            print("[OK] No console errors")

        # 最终截图
        page.screenshot(path='D:/project-ai-coder/standard-rag/file_import_page_final.png', full_page=True)
        print("\nScreenshot saved: file_import_page_final.png")

        browser.close()
        print("\n=== Test completed ===")

if __name__ == '__main__':
    test_file_import_page()