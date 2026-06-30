"""Word 文档预览 - 将 .docx 转换为 HTML。"""
from docx import Document
from pathlib import Path

def docx_to_html(file_path: str) -> str:
    """将 Word 文档转换为简单的 HTML。

    Args:
        file_path: Word 文件路径

    Returns:
        HTML 字符串
    """
    doc = Document(file_path)

    html_parts = ['<!DOCTYPE html>', '<html>', '<head>',
                   '<meta charset="utf-8">',
                   '<style>',
                   'body { font-family: Arial, sans-serif; padding: 20px; max-width: 800px; margin: 0 auto; }',
                   'h1 { color: #333; border-bottom: 2px solid #333; padding-bottom: 5px; }',
                   'h2 { color: #555; border-bottom: 1px solid #555; padding-bottom: 3px; }',
                   'h3 { color: #666; }',
                   'p { margin: 10px 0; line-height: 1.6; }',
                   'table { border-collapse: collapse; width: 100%; margin: 10px 0; }',
                   'td, th { border: 1px solid #ddd; padding: 8px; text-align: left; }',
                   'th { background-color: #f2f2f2; }',
                   '</style>',
                   '</head>', '<body>']

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue

        # 根据样式确定标签
        style_name = (para.style.name or '').lower()

        if 'heading 1' in style_name or '标题 1' in style_name:
            html_parts.append(f'<h1>{text}</h1>')
        elif 'heading 2' in style_name or '标题 2' in style_name:
            html_parts.append(f'<h2>{text}</h2>')
        elif 'heading 3' in style_name or '标题 3' in style_name:
            html_parts.append(f'<h3>{text}</h3>')
        elif 'heading' in style_name or '标题' in style_name:
            html_parts.append(f'<h3>{text}</h3>')
        else:
            html_parts.append(f'<p>{text}</p>')

    # 处理表格
    for table in doc.tables:
        html_parts.append('<table>')
        for i, row in enumerate(table.rows):
            cells = [cell.text.strip() for cell in row.cells]
            if i == 0:
                html_parts.append('<thead><tr>')
                for cell in cells:
                    html_parts.append(f'<th>{cell}</th>')
                html_parts.append('</tr></thead><tbody>')
            else:
                html_parts.append('<tr>')
                for cell in cells:
                    html_parts.append(f'<td>{cell}</td>')
                html_parts.append('</tr>')
        html_parts.append('</tbody></table>')

    html_parts.append('</body></html>')
    return '\n'.join(html_parts)


if __name__ == '__main__':
    # 测试转换
    test_file = 'D:/data/to-HKYang/NVH/TB车身NVH建模规范.docx'
    html = docx_to_html(test_file)

    output_file = 'test_preview.html'
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(html)

    print(f'转换成功，输出到 {output_file}')