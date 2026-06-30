"""检查 PDF 提取字符的 Unicode 值。"""
import fitz

pdf_path = "D:/data/to-HKYang/CFD相关标准/除霜除雾(国标)-讨论稿.pdf"

doc = fitz.open(pdf_path)

page = doc[0]
text = page.get_text("text")

# 显示前 50 个字符的 Unicode 信息
print("前 50 个字符的 Unicode 信息:")
print("=" * 60)

count = 0
for ch in text:
    if ch.isspace():
        continue

    count += 1
    if count > 50:
        break

    codepoint = ord(ch)
    hex_str = f"U+{codepoint:04X}"

    # 判断字符类型
    char_type = ""
    if codepoint < 0x007F:
        char_type = "ASCII"
    elif 0x4E00 <= codepoint <= 0x9FFF:
        char_type = "CJK统一"
    elif 0xE000 <= codepoint <= 0xF8FF:
        char_type = "私有区域"
    elif codepoint > 0xFFFF:
        char_type = "BMP之外"
    else:
        char_type = "其他"

    print(f"{count:3d}. '{ch}' -> {hex_str} ({char_type})")

doc.close()