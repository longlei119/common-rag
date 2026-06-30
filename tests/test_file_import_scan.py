from __future__ import annotations

from standard_rag.server.file_import import _is_supported_import_file


def test_supported_import_file_skips_appledouble_pdf():
    path = "/app/data/to-HKYang/Standard Library/North America/Public Domain/U.S.NCAP/Side Impact/._B&D-SI3.1D-8 SID IIs Calibration Procedure.pdf"

    assert _is_supported_import_file(path) is False


def test_supported_import_file_accepts_regular_pdf():
    path = "/app/data/to-HKYang/Layout-20171110-PDF/regular.pdf"

    assert _is_supported_import_file(path) is True


def test_supported_import_file_skips_macos_archive_dir():
    path = "/app/data/to-HKYang/__MACOSX/Layout-20171110-PDF/file.pdf"

    assert _is_supported_import_file(path) is False
