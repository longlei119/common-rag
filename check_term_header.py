"""检查 '3 术语和定义' 标题的格式。"""
import fitz
import re

pdf_path = "D:/data/to-HKYang/CFD相关标准/除霜除雾(国标)-讨论稿.pdf"

doc = fitz.open(pdf_path)
page = doc[3]  # 第 4 页
text = page.get_text("text")

# 查找包含 "术语" 的行
lines = text.split('\n')
for i, line in enumerate(lines):
    if '术语' in line or 'Defrosting' in line:
        print(f"Line {i}: {line}")

doc.close()