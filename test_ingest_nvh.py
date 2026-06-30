"""测试 NVH 目录入库，查看详细错误。"""
import os
os.environ['STDRAG_CONFIG_PATH'] = 'configs/mysql.yaml'

from pathlib import Path
from standard_rag.sdk import RAGClient

rag = RAGClient.from_config_file('configs/mysql.yaml')

# 测试入库 NVH 目录
nvh_path = Path('D:/data/to-HKYang/NVH')

# 列出所有文件，过滤掉 ._ 开头的 macOS 元数据文件
files = [f for f in nvh_path.glob('*') if f.is_file() and not f.name.startswith('._')]
print(f"找到 {len(files)} 个有效文件")

for f in files[:5]:  # 只测试前 5 个文件
    print(f"\n尝试入库: {f.name}")
    try:
        result = rag.ingest(str(f))
        print(f"  成功: doc_id={result.doc_id}, chunks={result.chunk_count}")
    except Exception as e:
        print(f"  失败: {e}")
        import traceback
        traceback.print_exc()
