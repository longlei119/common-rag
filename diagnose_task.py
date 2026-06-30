#!/usr/bin/env python3
"""诊断任务问题"""

import requests

API_BASE = "http://127.0.0.1:8003"

print("=" * 80)
print("1. 获取任务列表")
print("=" * 80)

try:
    r = requests.get(f"{API_BASE}/api/file-import/tasks", timeout=10)
    if r.status_code == 200:
        data = r.json()
        tasks = data.get("data", [])
        print(f"发现 {len(tasks)} 个任务:")
        for task in tasks:
            print(f"\n  任务ID: {task.get('id')}")
            print(f"  名称: {task.get('task_name')}")
            print(f"  状态: {task.get('status')}")
            print(f"  进度: {task.get('processed_files')}/{task.get('total_files')}")
            print(f"  分块: {task.get('total_chunks')}")
            if task.get('error_message'):
                print(f"  错误: {task.get('error_message')}")
except Exception as e:
    print(f"错误: {e}")

print("\n" + "=" * 80)
print("2. 获取最新任务的详细进度")
print("=" * 80)

try:
    # 获取最新任务的进度
    task_id = tasks[-1].get('id') if tasks else 6
    print(f"检查任务ID={task_id}")

    r = requests.get(f"{API_BASE}/api/file-import/task/{task_id}/progress", timeout=10)
    if r.status_code == 200:
        data = r.json()
        p = data.get("data", {})
        print(f"状态: {p.get('status')}")
        print(f"进度: {p.get('processedFiles')}/{p.get('totalFiles')}")
        print(f"总分块: {p.get('totalChunks')}")
        print(f"当前文件: {p.get('currentFile')}")
        if p.get('errorMessage'):
            print(f"错误信息: {p.get('errorMessage')}")
except Exception as e:
    print(f"错误: {e}")

print("\n" + "=" * 80)
print("3. 获取任务的文件列表 (前10个)")
print("=" * 80)

try:
    r = requests.get(f"{API_BASE}/api/file-import/task/{task_id}/files?size=20", timeout=10)
    if r.status_code == 200:
        data = r.json()
        files = data.get("records", [])
        print(f"共 {data.get('total')} 个文件，显示前20个:")
        print("\n状态统计:")
        status_count = {}
        for f in files:
            status = f.get('status', 'UNKNOWN')
            status_count[status] = status_count.get(status, 0) + 1
        print(f"  {status_count}")
        print("\n文件详情:")
        for i, f in enumerate(files[:10]):
            print(f"  {i+1}. {f.get('fileName')}")
            print(f"      状态: {f.get('status')}")
            print(f"      分块: {f.get('chunkCount')}")
            if f.get('errorMessage'):
                print(f"      错误: {f.get('errorMessage')}")
except Exception as e:
    print(f"错误: {e}")

print("\n" + "=" * 80)
print("4. 检查是否这些文件已存在于文档库中 (通过路径检查)")
print("=" * 80)

try:
    # 检查文档列表
    r = requests.get(f"{API_BASE}/docs?page=1&page_size=5", timeout=10)
    if r.status_code == 200:
        data = r.json()
        docs = data.get("docs", [])
        print(f"文档库中有 {data.get('total')} 个文档:")
        for d in docs:
            print(f"  - {d.get('docName') or d.get('docId')} ({d.get('source', '')[:50]})")
except Exception as e:
    print(f"错误: {e}")
