#!/usr/bin/env python3
"""重置数据 - 删除文档和向量数据"""

import requests
import sys

API_BASE = "http://127.0.0.1:8003"

print("=" * 80)
print("1. 先检查并停止正在运行的任务")
print("=" * 80)

try:
    # 获取任务列表
    r = requests.get(f"{API_BASE}/api/file-import/tasks", timeout=10)
    if r.status_code == 200:
        data = r.json()
        tasks = data.get("data", [])
        print(f"发现 {len(tasks)} 个任务")
        for task in tasks:
            task_id = task.get('id')
            status = task.get('status')
            print(f"  - 任务ID={task_id}, 状态={status}")
            # 停止任务 - 更新状态为COMPLETED
            if status == 'RUNNING':
                print(f"  正在停止任务 {task_id}...")
                # 调用暂停API
                pause_r = requests.post(f"{API_BASE}/api/file-import/task/{task_id}/pause")
                print(f"  暂停结果: {pause_r.status_code}")
except Exception as e:
    print(f"警告: {e}")

print("\n" + "=" * 80)
print("数据清理建议")
print("=" * 80)
print("\n要完全清理数据，您需要：")
print("\n方案1 - 如果用Docker Compose (推荐):")
print("  1. 停止服务: docker-compose down -v")
print("  2. 删除旧数据 (可选): docker volume rm common-rag_mysql_data common-rag_milvus_data common-rag_etcd_data common-rag_minio_data")
print("  3. 重新启动: docker-compose up -d")
print("\n方案2 - 只要删除文档数据:")
print("  1. 通过API删除文档")
print("\n方案3 - 只重新创建数据库表 (init.sql):")
print("  1. 让我帮您直接连接MySQL清空数据")
print("\n" + "=" * 80)
print("请选择方案，或者按Enter让我帮您用方案2开始清理文档...")
