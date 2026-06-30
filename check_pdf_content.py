"""检查 PDF 文件的原始提取内容。"""
import fitz

pdf_path = "D:/data/to-HKYang/CFD相关标准/除霜除雾(国标)-讨论稿.pdf"

doc = fitz.open(pdf_path)

print(f"总页数: {doc.page_count}")
print("\n前 3 页的原始提取内容：\n")

for i in range(min(3, doc.page_count)):
    page = doc[i]
    text = page.get_text("text")
    print(f"=== 第 {i+1} 页 ===")
    print(text[:500])  # 只显示前 500 字符
    print("\n")

doc.close()