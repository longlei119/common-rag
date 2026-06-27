"""使用 Doubao 多模态 Embedding API 灌入数据，支持续传。

用法:
    python scripts/ingest_with_api.py --limit 100000 --batch 20

如果中断（额度不足、网络问题等），下次运行会自动从断点继续。
进度保存在 data/ingest_progress.json。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import httpx
import asyncio

from standard_rag.core.types import Document, Chunk
from standard_rag.stores.meta.sqlite import SQLiteMetaStore
from standard_rag.stores.vector.milvus import MilvusVectorStore

# Doubao API 配置
DOUBAO_API_KEY = "ark-bfd15cc4-93a8-4787-8617-5b34ce31516c-1f88a"
DOUBAO_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DOUBAO_MODEL = "doubao-embedding-vision-251215"

# 续传状态文件
PROGRESS_FILE = Path("data/ingest_progress.json")


def load_progress() -> dict:
    """加载灌入进度。"""
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {"ingested_ids": [], "last_index": 0, "total": 0, "failed_ids": []}


def save_progress(progress: dict) -> None:
    """保存灌入进度。"""
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS_FILE, 'w', encoding='utf-8') as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)


class DoubaoEmbedder:
    """Doubao 多模态 Embedding API（支持并发）。"""

    def __init__(self, api_key: str, base_url: str, model: str, concurrency: int = 10):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.concurrency = concurrency
        self._dim = None

    async def _embed_one(self, client: httpx.AsyncClient, text: str) -> list[float]:
        resp = await client.post(
            f"{self.base_url}/embeddings/multimodal",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "encoding_format": "float",
                "input": [{"type": "text", "text": text}],
            },
            timeout=60,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Embedding API 失败: {resp.status_code} {resp.text}")
        return resp.json()["data"]["embedding"]

    async def _embed_batch_async(self, texts: list[str]) -> list[list[float]]:
        async with httpx.AsyncClient() as client:
            tasks = [self._embed_one(client, t) for t in texts]
            return await asyncio.gather(*tasks)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """批量生成向量（并发调用）。"""
        return asyncio.run(self._embed_batch_async(texts))

    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed(["probe"])[0])
        return self._dim


def ingest_with_api(
    corpus_file: str,
    limit: int = 0,
    batch_size: int = 20,
    collection_name: str = "dureader_api_test",
    resume: bool = True,
) -> dict:
    """使用 Doubao API 灌入数据，支持续传。

    Args:
        corpus_file: corpus.json 文件路径
        limit: 灌入文档数量限制（0 表示全部）
        batch_size: 批量 embedding 大小
        collection_name: Milvus collection 名称
        resume: 是否从断点续传

    Returns:
        灌入结果统计
    """
    # 加载进度
    progress = load_progress() if resume else {"ingested_ids": [], "last_index": 0, "total": 0, "failed_ids": []}
    ingested_ids = set(progress.get("ingested_ids", []))
    failed_ids = set(progress.get("failed_ids", []))
    start_index = progress.get("last_index", 0)

    # 初始化 Doubao Embedder
    print("初始化 Doubao Embedder...")
    embedder = DoubaoEmbedder(
        api_key=DOUBAO_API_KEY,
        base_url=DOUBAO_BASE_URL,
        model=DOUBAO_MODEL,
    )

    # 测试连通性并获取维度
    print("测试 API 连通性...")
    try:
        test_vec = embedder.embed(["测试"])
        dim = len(test_vec[0])
        print(f"  成功！向量维度: {dim}")
    except Exception as e:
        print(f"  API 连接失败: {e}")
        return {"error": str(e)}

    # 初始化 Milvus
    print(f"初始化 Milvus (collection={collection_name})...")
    milvus = MilvusVectorStore(
        uri="localhost:19530",
        collection_name=collection_name,
        dim=dim,
    )

    # SQLite 元数据存储
    db_path = Path("meta.db")
    meta_store = SQLiteMetaStore(str(db_path.resolve()))

    # 读取 corpus
    print(f"读取 {corpus_file}...")
    with open(corpus_file, 'r', encoding='utf-8') as f:
        docs = json.load(f)

    total_docs = len(docs)
    if limit > 0:
        docs = docs[:limit]

    # 计算需要处理的文档
    docs_to_process = docs[start_index:]
    already_done = len(ingested_ids)

    print(f"总文档数: {total_docs}")
    print(f"已灌入: {already_done}")
    print(f"待处理: {len(docs_to_process)} (从索引 {start_index} 开始)")

    if len(docs_to_process) == 0:
        print("所有文档已处理完成！")
        return {"total_docs": total_docs, "ingested": already_done, "resumed": True}

    # 批量灌入
    start_time = time.time()
    ingested = 0
    failed = 0
    batch_docs = []
    batch_texts = []

    for i, doc in enumerate(docs_to_process):
        actual_index = start_index + i
        doc_id = doc.get("_id") or doc.get("id")
        text = doc.get("text", "")
        title = doc.get("title", "") or text[:50].strip() + "..."

        if not doc_id or not text:
            continue

        # 跳过已灌入的
        if doc_id in ingested_ids:
            continue

        text = text[:512]

        document = Document(
            doc_id=doc_id,
            source=f"dureader://{doc_id}",
            mime="text/plain",
            content=text,
            tenant_id="dureader",
            meta={"source": f"dureader://{doc_id}", "title": title, "doc_name": title},
        )

        batch_docs.append(document)
        batch_texts.append(text)

        if len(batch_docs) >= batch_size:
            try:
                vectors = embedder.embed(batch_texts)
                for d, v in zip(batch_docs, vectors):
                    chunk = Chunk(
                        chunk_id=f"{d.doc_id}_0",
                        doc_id=d.doc_id,
                        tenant_id=d.tenant_id,
                        content=d.content,
                        meta=d.meta,
                    )
                    milvus.upsert([chunk], [v])
                    meta_store.upsert_doc(d)
                    meta_store.upsert_chunks([chunk])
                    ingested += 1
                    ingested_ids.add(d.doc_id)

                # 保存进度（每批次保存）
                progress["ingested_ids"] = list(ingested_ids)
                progress["last_index"] = actual_index + 1
                progress["total"] = already_done + ingested
                save_progress(progress)

            except Exception as e:
                print(f"\n  批次失败: {e}")
                print(f"  保存进度，可下次续传...")
                # 记录失败的 doc_id
                for d in batch_docs:
                    failed_ids.add(d.doc_id)
                progress["failed_ids"] = list(failed_ids)
                progress["last_index"] = actual_index
                save_progress(progress)
                failed += len(batch_docs)
                # 如果是额度问题，暂停
                if "quota" in str(e).lower() or "rate" in str(e).lower() or "limit" in str(e).lower():
                    print(f"\n检测到额度限制，暂停灌入。进度已保存，下次运行将续传。")
                    return {
                        "total_docs": total_docs,
                        "ingested": already_done + ingested,
                        "failed": failed,
                        "paused": True,
                        "reason": str(e),
                    }

            batch_docs = []
            batch_texts = []

            # 进度
            elapsed = time.time() - start_time
            rate = ingested / elapsed if elapsed > 0 else 0
            percent = (already_done + ingested) / total_docs * 100
            eta = (total_docs - already_done - ingested) / rate / 60 if rate > 0 else 0
            print(f"[{already_done + ingested}/{total_docs}] {percent:.1f}% | 速率: {rate:.1f} 篇/秒 | 预估剩余: {eta:.1f} 分钟")

    # 处理剩余
    if batch_docs:
        try:
            vectors = embedder.embed(batch_texts)
            for d, v in zip(batch_docs, vectors):
                chunk = Chunk(
                    chunk_id=f"{d.doc_id}_0",
                    doc_id=d.doc_id,
                    tenant_id=d.tenant_id,
                    content=d.content,
                    meta=d.meta,
                )
                milvus.upsert([chunk], [v])
                meta_store.upsert_doc(d)
                meta_store.upsert_chunks([chunk])
                ingested += 1
                ingested_ids.add(d.doc_id)

            # 保存最终进度
            progress["ingested_ids"] = list(ingested_ids)
            progress["last_index"] = start_index + len(docs_to_process)
            progress["total"] = already_done + ingested
            progress["failed_ids"] = list(failed_ids)
            save_progress(progress)

        except Exception as e:
            print(f"\n  最后批次失败: {e}")
            for d in batch_docs:
                failed_ids.add(d.doc_id)
            progress["failed_ids"] = list(failed_ids)
            save_progress(progress)
            failed += len(batch_docs)

    elapsed = time.time() - start_time

    # 验证
    print("\n验证结果:")
    all_docs = meta_store.list_docs(tenant_id="dureader")
    print(f"  SQLite 文档数: {all_docs['total']}")

    # 如果全部完成，清除进度文件
    if already_done + ingested >= total_docs:
        print("  全部完成！清除进度文件...")
        PROGRESS_FILE.unlink(missing_ok=True)

    return {
        "total_docs": total_docs,
        "ingested": already_done + ingested,
        "failed": failed + len(failed_ids),
        "elapsed_seconds": elapsed,
        "rate": ingested / elapsed if elapsed > 0 and ingested > 0 else 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="使用 Doubao API 灌入数据（支持续传）")
    parser.add_argument("--corpus", default="data/dureader_small.json")
    parser.add_argument("--limit", type=int, default=0, help="灌入数量限制（0=全部）")
    parser.add_argument("--batch", type=int, default=20, help="批量大小")
    parser.add_argument("--collection", default="dureader_api_test")
    parser.add_argument("--reset", action="store_true", help="重置进度，重新开始")

    args = parser.parse_args()

    # 如果指定 reset，清除进度文件
    if args.reset:
        Path("data/ingest_progress.json").unlink(missing_ok=True)
        print("进度已重置")

    result = ingest_with_api(
        corpus_file=args.corpus,
        limit=args.limit,
        batch_size=args.batch,
        collection_name=args.collection,
        resume=not args.reset,
    )

    print(f"\n完成！")
    print(f"  总文档: {result.get('total_docs', 0)}")
    print(f"  已灌入: {result.get('ingested', 0)} 篇")
    print(f"  失败: {result.get('failed', 0)} 篇")
    if result.get('paused'):
        print(f"  状态: 已暂停（{result.get('reason', '额度限制')}）")
        print(f"  下次运行将自动续传")
    else:
        print(f"  耗时: {result.get('elapsed_seconds', 0):.1f} 秒")
        print(f"  速率: {result.get('rate', 0):.1f} 篇/秒")