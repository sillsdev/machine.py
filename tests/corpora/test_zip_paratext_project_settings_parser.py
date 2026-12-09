from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ContextManager
from zipfile import ZipFile

from testutils.corpora_test_helpers import create_test_paratext_backup

from machine.corpora import UsfmStyleType, UsfmTextType, ZipParatextProjectSettingsParser


def test_parse() -> None:
    with _TestEnvironment() as env:
        settings = env.parser.parse()
        assert settings.guid == "a7e0b3ce0200736062f9f810a444dbfbe64aca35"
        assert settings.name == "Tes"
        assert settings.full_name == "Test"
        assert settings.encoding == "utf_8_sig"
        assert settings.versification.name.startswith("English")
        assert settings.file_name_prefix == ""
        assert settings.file_name_form == "41MAT"
        assert settings.file_name_suffix == "Tes.SFM"
        assert settings.biblical_terms_list_type == "Project"
        assert settings.biblical_terms_project_name == "Tes"
        assert settings.biblical_terms_file_name == "ProjectBiblicalTerms.xml"
        assert settings.language_code == "en"
        assert settings.translation_type == "Standard"
        assert settings.visibility == "Public"
        assert not settings.allow_invisible_chars


def test_parse_custom_stylesheet() -> None:
    with _TestEnvironment() as env:
        settings = env.parser.parse()
        test_tag = settings.stylesheet.get_tag("test")
        assert test_tag.style_type is UsfmStyleType.CHARACTER
        assert test_tag.text_type is UsfmTextType.OTHER


def test_is_daughter_project() -> None:
    with _TestEnvironment() as env:
        settings = env.parser.parse()
        assert settings.has_parent
        assert settings.is_daughter_project_of(settings)
        assert settings.parent is None

        env.parser = ZipParatextProjectSettingsParser(env.zip_file, settings)

        settings = env.parser.parse()
        assert settings.has_parent
        assert settings.is_daughter_project_of(settings)
        assert settings.parent is not None


class _TestEnvironment(ContextManager["_TestEnvironment"]):
    def __init__(self) -> None:
        self._temp_dir = TemporaryDirectory()
        archive_filename = create_test_paratext_backup(Path(self._temp_dir.name))
        self.zip_file = ZipFile(archive_filename)
        self.parser = ZipParatextProjectSettingsParser(self.zip_file)

    def __enter__(self) -> _TestEnvironment:
        return self

    def __exit__(self, type: Any, value: Any, traceback: Any) -> None:
        self.zip_file.close()
        self._temp_dir.cleanup()
