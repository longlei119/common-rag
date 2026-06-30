#!/usr/bin/env python
"""检查 Milvus 集合和索引信息。"""

from pymilvus import MilvusClient

# 连接到 Milvus
uri = "http://localhost:19530"
client = MilvusClient(uri=uri)

# 获取所有集合
collections = client.list_collections()
print(f"\n{'='*60}")
print(f"Milvus Collection Statistics")
print(f"{'='*60}")
print(f"Total collections: {len(collections)}")
print(f"\nCollection list:")
for i, coll in enumerate(collections, 1):
    print(f"  {i}. {coll}")

# 统计每个集合的数据量和索引信息
print(f"\n{'='*60}")
print(f"Collection Details")
print(f"{'='*60}")

total_rows = 0
for coll_name in collections:
    try:
        # 获取集合统计信息
        stats = client.get_collection_stats(collection_name=coll_name)
        row_count = stats.get("row_count", 0)
        total_rows += row_count

        print(f"\nCollection: {coll_name}")
        print(f"  Rows: {row_count}")

        # Check if it's a test collection
        is_test = "test" in coll_name.lower() or "5000" in coll_name
        if is_test:
            print(f"  [!] Test collection")

    except Exception as e:
        print(f"\nCollection: {coll_name}")
        print(f"  Error: {e}")

print(f"\n{'='*60}")
print(f"Summary")
print(f"{'='*60}")
print(f"Total collections: {len(collections)}")
print(f"Total rows: {total_rows}")
print(f"{'='*60}\n")

# Check for 5000 test collections
test_collections = [c for c in collections if "test" in c.lower() or "5000" in c]
if test_collections:
    print(f"\nFound {len(test_collections)} test-related collections:")
    for tc in test_collections:
        print(f"  - {tc}")
