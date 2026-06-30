#!/usr/bin/env python3
"""清理文档并准备重新开始"""

import requests
import time

API_BASE = "http://127.0.0.1:8003"

print("=" * 80)
print("步骤1: 停止所有任务")
print("=" * 80)

try:
    r = requests.get(f"{API_BASE}/api/file-import/tasks", timeout=10)
    if r.status_code == 200:
        data = r.json()
        tasks = data.get("data", [])
        for task in tasks:
            task_id = task.get('id')
            status = task.get('status')
            if status == 'RUNNING':
                print(f"暂停任务ID={task_id}...")
                try:
                    requests.post(f"{API_BASE}/api/file-import/task/{task_id}/pause", timeout=5)
                except:
                    pass
            # 删除任务
            print(f"删除任务ID={task_id}...")
            try:
                requests.delete(f"{API_BASE}/api/file-import/task/{task_id}", timeout=5)
            except:
                pass
except Exception as e:
    print(f"警告: {e}")

print("\n" + "=" * 80)
print("步骤2: 删除所有文档")
print("=" * 80)

try:
    # 获取所有文档
    r = requests.get(f"{API_BASE}/docs?page=1&page_size=100", timeout=10)
    if r.status_code == 200:
        data = r.json()
        docs = data.get("docs", [])
        total = data.get("total", 0)
        print(f"发现 {total} 个文档，删除前100个...")
        for doc in docs:
            doc_id = doc.get("docId") or doc.get("doc_id")
            if doc_id:
                try:
                    delete_r = requests.delete(f"{API_BASE}/docs/{doc_id}", timeout=5)
                    print(f"已删除: {doc.get('docName', doc_id)}")
                except Exception as e:
                    print(f"删除失败: {e}")
except Exception as e:
    print(f"警告: {e}")

print("\n" + "=" * 80)
print("清理完成！")
print("=" * 80)
print("\n现在您可以:")
print("1. 在浏览器中刷新页面")
print("2. 重新创建文件入库任务")
print("3. 开始入库")
print("\n或者，如果您想完全重置Docker数据，请在终端运行:")
print("  docker-compose down -v")
print("  docker-compose up -d")
