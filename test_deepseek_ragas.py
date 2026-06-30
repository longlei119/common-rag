"""测试 DeepSeek API 和 RAGAS 评估。

使用 mini 数据集进行快速验证。
"""

import os
import sys

# 设置环境变量
os.environ["DEEPSEEK_API_KEY"] = "sk-e157c45c35b14fe1a9fc2c34b69b62f5"

from openai import OpenAI

# 测试 DeepSeek API 连接
print("=== 测试 DeepSeek API 连接 ===")
client = OpenAI(
    api_key="sk-e157c45c35b14fe1a9fc2c34b69b62f5",
    base_url="https://api.deepseek.com/v1"
)

try:
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": "你好，请简短回复"}],
        max_tokens=50,
    )
    print(f"[OK] DeepSeek API 连接成功")
    print(f"回复: {response.choices[0].message.content[:100]}")
except Exception as e:
    print(f"[FAIL] DeepSeek API 连接失败: {e}")
    sys.exit(1)

print()

# 测试 RAGAS 评估
print("=== 测试 RAGAS 评估 ===")

from standard_rag.config import Settings, RagasConfig
from standard_rag.evaluate import RagasEvalRunner
from standard_rag.evaluate.dataset import GoldenSample
from standard_rag.evaluate.benchmarks import build_benchmark
from unittest.mock import MagicMock

# 加载 mini benchmark
bm = build_benchmark("mini")
if bm is None:
    print("[FAIL] 无法加载 mini benchmark")
    sys.exit(1)

corpus, queries, qrels = bm.load()
print(f"[OK] 加载 mini benchmark: {len(corpus)} docs, {len(queries)} queries")

# 创建 mock RAG（用于测试）
rag = MagicMock()

# Mock retriever
def mock_retrieve(query):
    results = []
    doc_ids = list(corpus.keys())[:query.top_k]
    for i, doc_id in enumerate(doc_ids):
        result = MagicMock()
        result.chunk = MagicMock()
        result.chunk.content = corpus.get(doc_id, "")[:500]
        result.chunk.doc_id = doc_id
        result.score = 0.9 - i * 0.1
        results.append(result)
    return results

rag.retriever.retrieve = mock_retrieve

# Mock answerer - 使用 DeepSeek 生成答案
from standard_rag.core.types import Query, RetrievalResult

def mock_answer(query, results):
    contexts = "\n".join([r.chunk.content for r in results[:3]])
    prompt = f"""基于以下上下文回答问题，答案要简洁：

上下文：
{contexts}

问题：{query.query}

答案："""

    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"生成答案失败: {e}")
        return "无法生成答案"

rag.answerer = MagicMock()
rag.answerer.answer = mock_answer

# Mock settings
rag.settings = MagicMock()
rag.settings.ragas = RagasConfig(
    enabled=True,
    sample_size=3,  # 只测试 3 条
    top_k=3,
    metrics=["faithfulness", "answer_relevancy"],  # 只测试这两个指标
    judge_provider="openai_compat",
    judge_model="deepseek-chat",
    judge_base_url="https://api.deepseek.com/v1",
    judge_api_key="sk-e157c45c35b14fe1a9fc2c34b69b62f5",
)
rag.settings.llm = MagicMock()
rag.settings.llm.provider = "openai_compat"
rag.settings.llm.model = "deepseek-chat"
rag.settings.llm.base_url = "https://api.deepseek.com/v1"
rag.settings.llm.api_key = "sk-e157c45c35b14fe1a9fc2c34b69b62f5"

# Mock meta_store
rag.meta_store = MagicMock()
rag.meta_store.list_chunks.return_value = []

# 创建测试样本
samples = [
    GoldenSample(
        query_id=qid,
        query=q,
        positive_doc_ids=qrels.get(qid, []),
    )
    for qid, q in queries.items()
    if qrels.get(qid)
][:3]

print(f"[OK] 创建 {len(samples)} 个测试样本")

# 运行评估
print()
print("=== 开始 RAGAS 评估 ===")

runner = RagasEvalRunner(
    rag=rag,
    samples=samples,
    corpus=corpus,
    tenant_id="deepseek_test",
    config=rag.settings.ragas,
    sample_size=3,
    top_k=3,
)

try:
    result = runner.run()
    print()
    print("=== RAGAS 评估结果 ===")
    print(f"样本数: {result.get('num_samples', 0)}")
    print()
    if result.get('metrics'):
        print("指标分数:")
        for metric, score in result['metrics'].items():
            print(f"  {metric}: {score:.4f}")
    else:
        print("未获得指标分数")

    print()
    if result.get('per_sample'):
        print("每条样本详情:")
        for sample in result['per_sample'][:3]:
            print(f"  query_id: {sample.get('query_id')}")
            print(f"  query: {sample.get('query', '')[:50]}...")
            print(f"  latency: {sample.get('latency_ms', 0):.1f}ms")
            if sample.get('scores'):
                print(f"  scores: {sample.get('scores')}")
            print()

    print(f"P50 latency: {result.get('latency_p50_ms', 0):.1f}ms")
    print(f"P95 latency: {result.get('latency_p95_ms', 0):.1f}ms")

except Exception as e:
    print(f"[FAIL] RAGAS 评估失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()
print("=== 测试完成 ===")