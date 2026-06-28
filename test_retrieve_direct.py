"""直接测试 RAGClient retrieve 方法，定位超时问题。"""

from standard_rag.sdk import RAGClient

print('创建 RAGClient（从配置文件）...')
client = RAGClient.from_config_file('config_api.yaml')

print(f'embedder: {client.embedder.name()}')
print(f'vector_store: {client.vector_store.__class__.__name__}')

print('\n开始检索...')
import time
t0 = time.time()
try:
    results = client.retrieve('邓紫棋是谁', tenant_id='dureader', top_k=5)
    dt = time.time() - t0
    print(f'检索耗时: {dt:.2f}s')
    print(f'结果数量: {len(results)}')
    if results:
        for i, r in enumerate(results[:3]):
            print(f'{i+1}. score={r.score:.3f} doc_id={r.chunk.doc_id}')
            print(f'   content: {r.chunk.content[:100]}...')
except Exception as e:
    print(f'检索错误: {e}')
    import traceback
    traceback.print_exc()