"""重新入库到 test512，使用项目标准 schema。"""
import json, time
from pathlib import Path
from standard_rag.config import Settings
from standard_rag.core.types import Chunk
from standard_rag.embedders import build_embedder
from standard_rag.stores.vector.milvus import MilvusVectorStore

# 加载数据
data = json.load(open("data/dureader_small.json", encoding="utf-8"))
print(f"加载 {len(data)} 条")

# 配置
s = Settings()
s.embedder.provider = "bge_small_zh"
s.embedder.dim = 512
s.vector_store.provider = "milvus"
s.vector_store.uri = "localhost:19530"
s.vector_store.collection_name = "test512"

# 初始化
embedder = build_embedder(s)
milvus = MilvusVectorStore(
    uri=s.vector_store.uri,
    collection_name=s.vector_store.collection_name,
    dim=512,
)

# 删除旧 collection
from pymilvus import MilvusClient
client = MilvusClient(uri=f"http://{s.vector_store.uri}")
if client.has_collection("test512"):
    client.drop_collection("test512")

# 重新创建（会自动创建正确的 schema）
milvus = MilvusVectorStore(
    uri=s.vector_store.uri,
    collection_name="test512",
    dim=512,
)

# 入库
t0 = time.time()
for i in range(0, len(data), 100):
    batch = data[i:i+100]
    texts = [d["text"] for d in batch]
    chunks = [
        Chunk(
            chunk_id=f"{d['_id']}_0",
            doc_id=d["_id"],
            tenant_id="test512",
            content=d["text"][:60000],
            meta={"source": f"dureader://{d['_id']}"},
        )
        for d in batch
    ]
    vecs = embedder.embed(texts)
    milvus.upsert(chunks, vecs)
    if (i + 100) % 1000 == 0:
        print(f"[{i+100}/{len(data)}] {time.time()-t0:.1f}s")

print(f"入库完成: {time.time()-t0:.1f}s")