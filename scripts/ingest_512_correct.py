"""正确入库 dureader_small.json 到 test512，走正常分块流程。"""
import json
import time
from pathlib import Path

from standard_rag.config import Settings
from standard_rag.sdk import RAGClient
from standard_rag.core.types import Document

# 配置
s = Settings.from_yaml_file('config_512_llm.yaml')
s.vector_store.collection_name = 'test512'
rag = RAGClient(settings=s, meta_store_path='meta_512.db')

# 加载数据
data = json.load(open('data/dureader_small.json', encoding='utf-8'))
print(f'加载 {len(data)} 条数据')

# 入库
t0 = time.time()
for i, d in enumerate(data):
    doc = Document(
        doc_id=d['_id'],
        source=f'dureader://{d["_id"]}',
        mime='text/plain',
        content=d['text'],
        tenant_id='test512',
        meta={'title': d.get('title', '')},
    )
    try:
        rag.ingest_pipeline.ingest_document(doc)
    except Exception as e:
        print(f'错误 {i}: {e}')
        continue

    if (i + 1) % 100 == 0:
        print(f'[{i+1}/{len(data)}] {time.time()-t0:.1f}s')

print(f'入库完成: {time.time()-t0:.1f}s')