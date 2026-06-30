"""使用 OCR 方式重新提取 PDF 内容。"""
import fitz

pdf_path = "D:/data/to-HKYang/CFD相关标准/除霜除雾(国标)-讨论稿.pdf"

doc = fitz.open(pdf_path)

print(f"总页数: {doc.page_count}")
print("\n使用 OCR 提取前 2 页内容：\n")

for i in range(min(2, doc.page_count)):
    page = doc[i]

    # 渲染页面为图片
    pix = page.get_pixmap(dpi=200)

    # 保存图片
    img_path = f"page_{i+1}.png"
    pix.save(img_path)

    print(f"=== 第 {i+1} 页（已渲染为 {img_path}） ===")

    # 尝试 OCR
    try:
        from rapidocr_onnxruntime import RapidOCR
        import cv2
        import numpy as np

        # 读取图片
        img = cv2.imread(img_path)

        # OCR
        ocr = RapidOCR()
        result, _ = ocr(img)

        if result:
            lines = [item[1] for item in result if item and len(item) >= 2 and item[1]]
            ocr_text = "\n".join(lines)
            print(ocr_text[:500])
        else:
            print("OCR 未提取到内容")
    except ImportError:
        print("OCR 库未安装，无法使用 OCR")

    print("\n")

doc.close()