"""测试乱码检测逻辑。"""
from standard_rag.loaders.pdf import _has_garbled_text

# 测试文本（包含私有区域字符）
test_texts = [
    "正常的中文名称",  # 正常
    "除霜除雾系统",  # 正常
    "闄ょ湝闄ょ浘",  # 私有区域字符（乱码）
    "Normal English text",  # 正常
    "混合文本",  # 混合（超过20%乱码）
]

for text in test_texts:
    is_garbled = _has_garbled_text(text)
    print(f"文本: {text[:30]}...")
    print(f"  是否乱码: {is_garbled}")
    print()