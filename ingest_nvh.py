"""批量入库 NVH 目录的文档。

只处理支持的格式（.docx, .pdf, .txt 等），跳过不支持的格式并给出提示。
"""

import os
os.environ['STDRAG_CONFIG_PATH'] = 'configs/mysql.yaml'

from pathlib import Path
from standard_rag.sdk import RAGClient

rag = RAGClient.from_config_file('configs/mysql.yaml')

# NVH 目录
nvh_path = Path('D:/data/to-HKYang/NVH')

# 查找所有文件
all_files = [f for f in nvh_path.iterdir() if f.is_file() and not f.name.startswith('._')]

# 按扩展名分类
supported_exts = {'.docx', '.pdf', '.txt', '.md', '.xlsx', '.pptx'}
doc_files = []
docx_files = []
other_supported = []

for f in all_files:
    ext = f.suffix.lower()
    if ext == '.doc':
        doc_files.append(f)
    elif ext == '.docx':
        docx_files.append(f)
    elif ext in supported_exts:
        other_supported.append(f)

print(f"找到 {len(all_files)} 个文件：")
print(f"  [OK] .docx 文件: {len(docx_files)} 个（可直接入库）")
print(f"  [!!] .doc 文件: {len(doc_files)} 个（需要转换）")
print(f"  [OK] 其他支持格式: {len(other_supported)} 个")
print()

# 入库 .docx 文件
if docx_files:
    print(f"开始入库 {len(docx_files)} 个 .docx 文件...")
    success_count = 0
    for f in docx_files:
        try:
            result = rag.ingest(str(f))
            print(f"  [OK] {f.name}: {result.chunk_count} chunks")
            success_count += 1
        except Exception as e:
            print(f"  [FAIL] {f.name}: {e}")

    print(f"\n成功入库 {success_count}/{len(docx_files)} 个 .docx 文件")

# 入库其他支持格式的文件
if other_supported:
    print(f"\n开始入库 {len(other_supported)} 个其他格式文件...")
    success_count = 0
    for f in other_supported:
        try:
            result = rag.ingest(str(f))
            print(f"  [OK] {f.name}: {result.chunk_count} chunks")
            success_count += 1
        except Exception as e:
            print(f"  [FAIL] {f.name}: {e}")

    print(f"\n成功入库 {success_count}/{len(other_supported)} 个文件")

# 提示处理 .doc 文件
if doc_files:
    print("\n" + "="*70)
    print("[!!] 以下 .doc 文件需要转换为 .docx 格式后才能入库：")
    print("="*70)
    for i, f in enumerate(doc_files, 1):
        print(f"  {i:2d}. {f.name}")

    print("\n转换方法：")
    print("  1. 使用 Microsoft Word 打开 .doc 文件，另存为 .docx 格式")
    print("  2. 安装 LibreOffice: https://www.libreoffice.org/")
    print("     然后运行: soffice --headless --convert-to docx *.doc")
    print("  3. 使用在线转换工具: https://cloudconvert.com/doc-to-docx")

    print("\n转换完成后，再次运行此脚本即可入库所有文档。")
