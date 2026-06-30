"""批量转换 .doc 文件为 .docx 格式。

需要安装 LibreOffice 或使用 Python 的 python-docx + antiword 组合。
"""

import subprocess
import sys
from pathlib import Path

def convert_with_libreoffice(doc_files: list[Path], output_dir: Path):
    """使用 LibreOffice 批量转换（推荐）。"""
    try:
        # 检查 LibreOffice 是否可用
        result = subprocess.run(
            ["soffice", "--version"],
            capture_output=True,
            text=True
        )
        if result.returncode != 0:
            print("LibreOffice 未安装或不在 PATH 中")
            return False

        print(f"使用 LibreOffice: {result.stdout.strip()}")
        print(f"\n开始转换 {len(doc_files)} 个文件...")

        # LibreOffice 批量转换
        cmd = [
            "soffice",
            "--headless",
            "--convert-to", "docx",
            "--outdir", str(output_dir),
            *[str(f) for f in doc_files]
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ 转换成功！")
            print(result.stdout)
            return True
        else:
            print("❌ 转换失败：")
            print(result.stderr)
            return False

    except FileNotFoundError:
        print("LibreOffice 未安装")
        return False


def convert_with_python(doc_files: list[Path], output_dir: Path):
    """使用 Python 库转换（需要额外依赖）。"""
    try:
        import subprocess

        print(f"\n尝试使用 antiword + python-docx 转换...")
        print("需要先安装 antiword 工具")

        # 这里需要 antiword 工具，Windows 上不太方便
        print("\n⚠️  Windows 环境建议使用 LibreOffice 进行转换")
        return False

    except Exception as e:
        print(f"转换失败: {e}")
        return False


def main():
    # 目标目录
    nvh_path = Path("D:/data/to-HKYang/NVH")
    output_dir = nvh_path / "docx_converted"

    # 查找所有 .doc 文件（排除 ._ 开头的文件）
    doc_files = [f for f in nvh_path.glob("*.doc") if not f.name.startswith("._")]

    if not doc_files:
        print("未找到 .doc 文件")
        return

    print(f"找到 {len(doc_files)} 个 .doc 文件：")
    for f in doc_files:
        print(f"  - {f.name}")

    # 创建输出目录
    output_dir.mkdir(exist_ok=True)

    # 尝试使用 LibreOffice 转换
    if not convert_with_libreoffice(doc_files, output_dir):
        # 备选方案：使用 Python 库
        if not convert_with_python(doc_files, output_dir):
            print("\n" + "="*60)
            print("无法自动转换，请手动处理：")
            print("="*60)
            print("\n方法 1: 使用 Microsoft Word 批量转换")
            print("  1. 打开 Word")
            print("  2. 文件 -> 打开 -> 选择所有 .doc 文件")
            print("  3. 另存为 -> 选择 .docx 格式")

            print("\n方法 2: 安装 LibreOffice 后运行此脚本")
            print("  下载: https://www.libreoffice.org/download/download/")
            print("  安装后，soffice 命令会自动添加到 PATH")

            print("\n方法 3: 使用在线转换工具")
            print("  - https://www.zamzar.com/convert/doc-to-docx/")
            print("  - https://cloudconvert.com/doc-to-docx")


if __name__ == "__main__":
    main()
