"""重新入库测试目录页过滤。"""
import os
os.environ['STDRAG_CONFIG_PATH'] = 'configs/mysql.yaml'

from standard_rag.sdk import RAGClient

rag = RAGClient.from_config_file('configs/mysql.yaml')

# 删除旧文档
doc_id = "doc_5bdd0d180650"
print(f"删除旧文档: {doc_id}")
rag.delete_doc(doc_id)

# 重新入库
pdf_path = "D:/data/to-HKYang/CFD相关标准/除霜除雾(国标)-讨论稿.pdf"
print(f"\n重新入库: {pdf_path}")

result = rag.ingest(pdf_path)
print(f"\n入库成功!")
print(f"  doc_id: {result.doc_id}")
print(f"  chunk_count: {result.chunk_count}")

# 查看分块的 section
chunks = rag.meta_store.list_chunks(result.doc_id)
print(f"\n前 15 个 chunk 的 section:")
for i, c in enumerate(chunks[:15]):
    section = c.get('section', '') or '(无)'
    tokens = c.get('tokens', 0)
    print(f"  {i:2d}. tokens={tokens:4d}, section={section[:60]}")