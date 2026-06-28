import json, time
from pathlib import Path
from sentence_transformers import SentenceTransformer
from pymilvus import MilvusClient, DataType

# 入库 5000 条
data = json.load(open("data/dureader_small.json", encoding="utf-8"))
model = SentenceTransformer(str(Path.home() / ".cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5/snapshots/7999e1d3359715c523056ef9478215996d62a620"))

client = MilvusClient(uri="http://localhost:19530")
if client.has_collection("test512"):
    client.drop_collection("test512")
schema = client.create_schema(auto_id=False)
schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
schema.add_field("vec", DataType.FLOAT_VECTOR, dim=512)
idx = client.prepare_index_params()
idx.add_index("vec", index_type="AUTOINDEX", metric_type="COSINE")
client.create_collection("test512", schema=schema, index_params=idx)

t0 = time.time()
for i in range(0, len(data), 100):
    batch = data[i:i+100]
    vecs = model.encode([d["text"] for d in batch], normalize_embeddings=True)
    rows = [{"id": d["_id"], "vec": v.tolist()} for d, v in zip(batch, vecs)]
    client.insert("test512", rows)
print(f"入库 {len(data)} 条, 耗时 {time.time()-t0:.1f}s")

# 检索测试 100 次
queries = [json.loads(l) for l in open(Path.home() / ".cache/standard-rag/benchmarks/dureader/queries.jsonl", encoding="utf-8")][:100]
t0 = time.time()
for q in queries:
    v = model.encode([q["text"]], normalize_embeddings=True)[0]
    client.search("test512", [v.tolist()], limit=10)
print(f"检索 100 次, 耗时 {time.time()-t0:.1f}s, QPS={100/(time.time()-t0):.1f}")