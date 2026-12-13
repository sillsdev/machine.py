from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ContextManager
from zipfile import ZipFile

from testutils.corpora_test_helpers import create_test_paratext_backup

from machine.corpora import ParatextBackupTextCorpus


def test_texts() -> None:
    with _TestEnvironment() as env:
        assert [t.id for t in env.corpus.texts] == ["LEV", "1CH", "MAT", "MRK", "JHN"]


def test_get_text() -> None:
    with _TestEnvironment() as env:
        mat = env.corpus.get_text("MAT")
        assert mat is not None
        assert any(mat.get_rows())

        luk = env.corpus.get_text("LUK")
        assert luk is None

        jhn = env.corpus.get_text("JHN")
        assert jhn is not None
        assert not any(jhn.get_rows())


def test_allow_invisible_chars_setting_is_used_for_row_text() -> None:
    with TemporaryDirectory() as temp_dir:
        source_archive = create_test_paratext_backup(Path(temp_dir))
        allow_archive = _create_backup_with_allow_invisible_chars(source_archive, Path(temp_dir) / "allow.zip", True)
        disallow_archive = _create_backup_with_allow_invisible_chars(
            source_archive, Path(temp_dir) / "disallow.zip", False
        )

        allow_text = ParatextBackupTextCorpus(allow_archive).get_text("MAT")
        assert allow_text is not None
        assert any("Verse~6~content." in row.text for row in allow_text.get_rows())

        disallow_text = ParatextBackupTextCorpus(disallow_archive).get_text("MAT")
        assert disallow_text is not None
        assert any("Verse\u00a06\u00a0content." in row.text for row in disallow_text.get_rows())


def _create_backup_with_allow_invisible_chars(source_archive: Path, target_archive: Path, allow: bool) -> Path:
    with ZipFile(source_archive) as source, ZipFile(target_archive, "w") as target:
        for entry in source.infolist():
            content = source.read(entry.filename)
            if entry.filename == "Settings.xml":
                assert b"</ScriptureText>" in content
                allow_value = b"T" if allow else b"F"
                content = content.replace(
                    b"</ScriptureText>",
                    b"<AllowInvisibleChars>" + allow_value + b"</AllowInvisibleChars>\n</ScriptureText>",
                )
            elif entry.filename == "41MATTes.SFM":
                assert b"Verse 6 content." in content
                content = content.replace(b"Verse 6 content.", b"Verse~6~content.")
            target.writestr(entry.filename, content)
    return target_archive


class _TestEnvironment(ContextManager["_TestEnvironment"]):
    def __init__(self) -> None:
        self._temp_dir = TemporaryDirectory()
        archive_filename = create_test_paratext_backup(Path(self._temp_dir.name))
        self._corpus = ParatextBackupTextCorpus(archive_filename)

    @property
    def corpus(self) -> ParatextBackupTextCorpus:
        return self._corpus

    def __enter__(self) -> _TestEnvironment:
        return self

    def __exit__(self, type: Any, value: Any, traceback: Any) -> None:
        self._temp_dir.cleanup()
