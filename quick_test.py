#!/usr/bin/env python3
"""快速测试 - 检查服务并诊断"""

import requests
import sys

print("=" * 80)
print("检查服务是否在运行...")
print("=" * 80)

try:
    r = requests.get("http://127.0.0.1:8003/health", timeout=5)
    print(f"[OK] 服务运行中，状态码: {r.status_code}")
    print(f"响应: {r.text}")
except Exception as e:
    print(f"[FAIL] 无法连接到服务: {e}")
    print("\n请先启动服务:")
    print("  - 如果用docker: docker-compose up -d")
    print("  - 或者在本地启动服务")
    sys.exit(1)

print("\n" + "=" * 80)
print("测试任务列表API...")
print("=" * 80)

try:
    r = requests.get("http://127.0.0.1:8003/api/file-import/tasks", timeout=5)
    print(f"API状态码: {r.status_code}")
    if r.status_code == 200:
        data = r.json()
        tasks = data.get("data", [])
        print(f"发现 {len(tasks)} 个任务:")
        for i, t in enumerate(tasks[:3]):
            print(f"  {i+1}. ID={t.get('id')}, name={t.get('task_name')}, status={t.get('status')}, files={t.get('processed_files')}/{t.get('total_files')}")
except Exception as e:
    print(f"API请求失败: {e}")

print("\n" + "=" * 80)
print("测试文档列表API...")
print("=" * 80)

try:
    r = requests.get("http://127.0.0.1:8003/docs", timeout=5)
    print(f"API状态码: {r.status_code}")
    if r.status_code == 200:
        data = r.json()
        docs = data.get("docs", [])
        print(f"发现 {len(docs)} 个文档")
except Exception as e:
    print(f"API请求失败: {e}")

print("\n" + "=" * 80)
print("服务健康检查完成")
print("=" * 80)
