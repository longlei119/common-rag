"""测试 PDF 文件的乱码检测。"""
import fitz
from standard_rag.loaders.pdf import _has_garbled_text

pdf_path = "D:/data/to-HKYang/CFD相关标准/除霜除雾(国标)-讨论稿.pdf"

doc = fitz.open(pdf_path)

for i in range(min(3, doc.page_count)):
    page = doc[i]
    text = page.get_text("text")

    is_garbled = _has_garbled_text(text)

    # 统计字符类型
    total = sum(1 for ch in text if not ch.isspace())
    pua_count = sum(1 for ch in text if 0xE000 <= ord(ch) <= 0xF8FF)

    print(f"第 {i+1} 页:")
    print(f"  总字符数: {total}")
    print(f"  私有区域字符数: {pua_count}")
    print(f"  私有区域字符占比: {pua_count/total*100:.1f}%" if total > 0 else "  0%")
    print(f"  判定为乱码: {is_garbled}")
    print()

doc.close()