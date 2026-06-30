#!/usr/bin/env python3
"""打开浏览器查看任务进度"""

from playwright.sync_api import sync_playwright
import time

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)  # 显示浏览器
    page = browser.new_page()

    print("正在打开浏览器...")
    page.goto('http://127.0.0.1:8003/#file-import', wait_until='networkidle')
    page.wait_for_timeout(1000)

    print("\n" + "=" * 80)
    print("浏览器已打开！")
    print("=" * 80)
    print("\n请在浏览器中:")
    print("1. 在任务列表中点击任务名称（批量文档入库）")
    print("2. 查看任务进度")
    print("3. 查看文件列表的处理状态")
    print("\n按Ctrl+C可以停止脚本...")
    print("\n浏览器将保持打开状态...")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n正在关闭...")

    browser.close()
