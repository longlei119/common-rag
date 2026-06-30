"""检查 PDF 内容的标题结构。"""
import fitz

pdf_path = "D:/data/to-HKYang/CFD相关标准/除霜除雾(国标)-讨论稿.pdf"

doc = fitz.open(pdf_path)

print("检查各页的标题结构：")
print("=" * 70)

for i in range(min(6, doc.page_count)):
    page = doc[i]
    text = page.get_text("text")

    # 查找编号标题
    import re
    numbered_headers = re.findall(r'^[ \t]*(\d+(?:\.\d+){0,5})[\.、\s]+(.{5,50})', text, re.MULTILINE)

    print(f"\n第 {i+1} 页:")
    print(f"  找到 {len(numbered_headers)} 个编号标题")
    for num, title in numbered_headers[:8]:  # 只显示前8个
        print(f"    {num} {title[:40]}")

doc.close()