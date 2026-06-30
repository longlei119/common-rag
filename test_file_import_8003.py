#!/usr/bin/env python3
"""测试文件入库功能 - 端口8003"""

from playwright.sync_api import sync_playwright
import time
import os

def test_file_import():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)  # 显示浏览器
        page = browser.new_page()

        # 监听 console 输出
        console_logs = []
        page.on("console", lambda msg: console_logs.append(f"[{msg.type}] {msg.text}"))

        # 监听请求
        requests = []
        page.on("request", lambda req: requests.append(f"[{req.method}] {req.url}"))

        # 监听响应
        responses = []
        def handle_response(response):
            status = response.status
            url = response.url
            responses.append(f"[{status}] {url}")

        page.on("response", handle_response)

        print("=" * 80)
        print("导航到文件入库页面...")
        print("=" * 80)

        try:
            page.goto('http://127.0.0.1:8003/#file-import', wait_until='networkidle', timeout=10000)
            print("[OK] 页面加载成功")
        except Exception as e:
            print(f"[FAIL] 页面加载失败: {e}")
            browser.close()
            return

        page.wait_for_timeout(2000)

        # 截图1 - 初始页面
        page.screenshot(path='D:/project/common-rag/test_screenshot_1_initial.png', full_page=True)
        print("[OK] 截图1已保存: test_screenshot_1_initial.png")

        print("\n" + "=" * 80)
        print("检查页面元素...")
        print("=" * 80)

        # 检查任务列表
        tasks_table = page.locator('#fi-tasks')
        if tasks_table.count() > 0:
            print("[OK] 任务列表存在")

            # 检查是否有任务
            task_rows = page.locator('#fi-tasks tbody tr').all()
            print(f"  发现 {len(task_rows)} 个任务")

            if len(task_rows) > 0:
                # 点击第一个任务
                print("\n点击第一个任务...")
                first_task_link = task_rows[0].locator('a.link').first
                if first_task_link.count() > 0:
                    first_task_link.click()
                    page.wait_for_timeout(2000)

                    # 截图2 - 任务详情
                    page.screenshot(path='D:/project/common-rag/test_screenshot_2_task_detail.png', full_page=True)
                    print("[OK] 截图2已保存: test_screenshot_2_task_detail.png")

                    # 检查任务状态
                    status_text = page.locator('#fi-status').text_content() if page.locator('#fi-status').count() > 0 else 'N/A'
                    print(f"  任务状态: {status_text}")

                    # 检查文件列表
                    files_table = page.locator('#fi-files tbody tr')
                    file_count = files_table.count()
                    print(f"  文件列表数量: {file_count}")

                    if file_count > 0:
                        print(f"\n前5个文件状态:")
                        for i in range(min(file_count, 5)):
                            file_row_text = files_table.nth(i).text_content()
                            print(f"  {i+1}. {file_row_text}")

                    # 检查开始按钮
                    start_btn = page.locator('#fi-btn-start')
                    if start_btn.count() > 0 and start_btn.is_visible():
                        print(f"\n[OK] '开始入库'按钮可见")
                        print(f"  按钮是否启用: {start_btn.is_enabled()}")

                        # 询问用户是否要点击开始
                        print("\n" + "=" * 80)
                        print("浏览器已打开，您可以手动测试")
                        print("=" * 80)
                        print("\n浏览器将保持打开状态30秒供您查看...")
                        print("\n您可以:")
                        print("1. 查看任务状态")
                        print("2. 点击'开始入库'按钮")
                        print("3. 查看浏览器控制台的错误信息 (F12)")
                        print("4. 查看Network标签页的请求")
                        print("\n30秒后浏览器将自动关闭...")

                        page.wait_for_timeout(30000)
                    else:
                        print(f"[WARN] '开始入库'按钮不可见或已隐藏")
                        print("  当前显示的按钮:")
                        print(f"  - 暂停按钮: {page.locator('#fi-btn-pause').is_visible()}")
                        print(f"  - 继续按钮: {page.locator('#fi-btn-resume').is_visible()}")
                else:
                    print("[WARN] 没有找到任务链接")
            else:
                print("[WARN] 任务列表为空，请先创建任务")
                print("\n提示: 您可以在浏览器中手动创建任务进行测试")
                page.wait_for_timeout(10000)
        else:
            print("[FAIL] 任务列表不存在")

        # 打印控制台日志
        print("\n" + "=" * 80)
        print("控制台日志 (Console Logs):")
        print("=" * 80)
        for log in console_logs[-20:]:  # 只显示最后20条
            print(f"  {log}")

        # 打印请求/响应
        print("\n" + "=" * 80)
        print("最近的请求:")
        print("=" * 80)
        for req in requests[-10:]:
            print(f"  {req}")

        browser.close()

if __name__ == '__main__':
    # 确保截图目录存在
    os.makedirs('D:/project/common-rag', exist_ok=True)
    test_file_import()
