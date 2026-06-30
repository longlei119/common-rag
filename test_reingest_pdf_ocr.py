"""重新入库除霜除雾文档，测试 OCR。"""
import os
os.environ['STDRAG_CONFIG_PATH'] = 'configs/mysql.yaml'

from standard_rag.sdk import RAGClient

rag = RAGClient.from_config_file('configs/mysql.yaml')

# 先删除旧文档
doc_id = "doc_5bdd0d180650"
print(f"删除旧文档: {doc_id}")
rag.delete_doc(doc_id)

# 重新入库
pdf_path = "D:/data/to-HKYang/CFD相关标准/除霜除雾(国标)-讨论稿.pdf"
print(f"\n重新入库: {pdf_path}")
print("正在处理（可能需要几分钟进行 OCR）...\n")

result = rag.ingest(pdf_path)
print(f"\n入库成功!")
print(f"  doc_id: {result.doc_id}")
print(f"  chunk_count: {result.chunk_count}")

# 查看分块策略
doc = rag.meta_store.get_doc(result.doc_id)
print(f"  chunking_strategy: {doc.get('chunking_strategy')}")

# 查看前几个分块的内容
chunks = rag.meta_store.list_chunks(result.doc_id)
print(f"\n前 5 个分块的内容预览:")
for i, chunk in enumerate(chunks[:5]):
    content = (chunk.get('content') or '')
    # 只显示可读的部分
    readable_part = content[:150].replace('\n', ' ')
    print(f"  {i+1}. section={chunk.get('section') or '(无)'}, tokens={chunk.get('tokens')}")
    print(f"     内容: {readable_part}...")