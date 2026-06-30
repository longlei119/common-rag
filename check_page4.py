"""检查 PDF 第 4 页的内容。"""
import fitz
import re

pdf_path = "D:/data/to-HKYang/CFD相关标准/除霜除雾(国标)-讨论稿.pdf"

doc = fitz.open(pdf_path)

print("检查第 4 页（应该包含术语定义）：")
print("=" * 70)

page = doc[3]  # 第 4 页（索引为 3）
text = page.get_text("text")

print(f"前 500 字符：")
print(text[:500])
print()
print("=" * 70)

# 查找编号标题
numbered_headers = re.findall(r'^[ \t]*(\d+(?:\.\d+){0,5})[\.、\s]+(.{5,80})', text, re.MULTILINE)

print(f"找到 {len(numbered_headers)} 个编号标题：")
for num, title in numbered_headers[:10]:
    print(f"  {num} {title[:60]}")

doc.close()