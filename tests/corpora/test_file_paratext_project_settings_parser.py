import shutil
from pathlib import Path

import pytest
from testutils.corpora_test_helpers import USFM_TEST_PROJECT_PATH
from testutils.memory_paratext_project_settings_parser import MemoryParatextProjectSettingsParser

from machine.corpora import FileParatextProjectSettingsParser, UsfmStyleType, UsfmTextType
from machine.scripture import VerseRef


def test_parse() -> None:
    parser = FileParatextProjectSettingsParser(USFM_TEST_PROJECT_PATH)
    settings = parser.parse()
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
    parser = FileParatextProjectSettingsParser(USFM_TEST_PROJECT_PATH)
    settings = parser.parse()
    test_tag = settings.stylesheet.get_tag("test")
    assert test_tag.style_type is UsfmStyleType.CHARACTER
    assert test_tag.text_type is UsfmTextType.OTHER


def test_parse_project_stylesheet_in_project_folder(tmp_path: Path) -> None:
    for name in ["Settings.xml", "Custom.vrs"]:
        shutil.copy(Path(USFM_TEST_PROJECT_PATH) / name, tmp_path / name)
    (tmp_path / "usfm.sty").write_text(
        "\\Marker zown\n\\Name zown - project copy\n\\StyleType Character\n\\TextType Other\n",
        encoding="utf-8",
    )

    settings = FileParatextProjectSettingsParser(tmp_path).parse()

    assert settings.stylesheet.get_tag("zown").style_type == UsfmStyleType.CHARACTER


@pytest.mark.parametrize("encoding", ["cp1252", "utf-8", "utf-8-sig", "utf-16", "utf-16-le"])
def test_parse_project_stylesheet_in_project_folder_non_utf8(tmp_path: Path, encoding: str) -> None:
    for name in ["Settings.xml", "Custom.vrs"]:
        shutil.copy(Path(USFM_TEST_PROJECT_PATH) / name, tmp_path / name)
    (tmp_path / "usfm.sty").write_bytes(
        "\\Marker zown\n\\Name versión\n\\StyleType Character\n\\TextType Other\n".encode(encoding)
    )

    settings = FileParatextProjectSettingsParser(tmp_path).parse()

    tag = settings.stylesheet.get_tag("zown")
    assert tag.name == "versión"
    assert tag.style_type is UsfmStyleType.CHARACTER
    assert tag.text_type is UsfmTextType.OTHER


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be"])
def test_parse_project_stylesheet_in_project_folder_ascii_utf_16_without_bom(tmp_path: Path, encoding: str) -> None:
    for name in ["Settings.xml", "Custom.vrs"]:
        shutil.copy(Path(USFM_TEST_PROJECT_PATH) / name, tmp_path / name)
    (tmp_path / "usfm.sty").write_bytes(
        "\\Marker zown\n\\Name plain\n\\StyleType Character\n\\TextType Other\n".encode(encoding)
    )

    settings = FileParatextProjectSettingsParser(tmp_path).parse()

    tag = settings.stylesheet.get_tag("zown")
    assert tag.name == "plain"
    assert tag.style_type is UsfmStyleType.CHARACTER


def test_parse_custom_stylesheet_overrides_project_stylesheet(tmp_path: Path) -> None:
    for name in ["Settings.xml", "Custom.vrs", "custom.sty"]:
        shutil.copy(Path(USFM_TEST_PROJECT_PATH) / name, tmp_path / name)
    (tmp_path / "usfm.sty").write_text(
        "\\Marker zown\n\\Name zown - project copy\n\\StyleType Character\n\\TextType Other\n"
        "\\Marker test\n\\Name test - project copy\n\\StyleType Paragraph\n\\TextType Title\n",
        encoding="utf-8",
    )

    settings = FileParatextProjectSettingsParser(tmp_path).parse()

    assert settings.stylesheet.get_tag("zown").style_type is UsfmStyleType.CHARACTER
    test_tag = settings.stylesheet.get_tag("test")
    assert test_tag.style_type is UsfmStyleType.CHARACTER
    assert test_tag.text_type is UsfmTextType.OTHER


def test_parse_custom_versification_with_duplicate_segments() -> None:
    settings_xml = (
        "<Settings><Guid>guid</Guid><Name>Test</Name><FullName>Test</FullName>"
        "<Encoding>65001</Encoding><Versification>4</Versification>"
        "<BiblicalTermsListSetting>Project::ProjectBiblicalTerms.xml</BiblicalTermsListSetting></Settings>"
    )
    parser = MemoryParatextProjectSettingsParser(
        {
            "Settings.xml": settings_xml,
            "custom.vrs": "*ESG 4:8,-,a\n*ESG 4:8,-,b\n",
        }
    )

    settings = parser.parse()

    reference = VerseRef("ESG", "4", "8", settings.versification)
    assert settings.versification.verse_segments[reference.bbbcccvvv] == {"", "b"}


def test_is_daughter_project() -> None:
    parser = FileParatextProjectSettingsParser(USFM_TEST_PROJECT_PATH)
    settings = parser.parse()
    assert settings.translation_type == "Standard"
    assert settings.visibility == "Public"
    assert not settings.allow_invisible_chars
    assert settings.has_parent
    assert settings.is_daughter_project_of(settings)
    assert settings.parent is None

    parser = FileParatextProjectSettingsParser(USFM_TEST_PROJECT_PATH, settings)
    settings = parser.parse()
    assert settings.has_parent
    assert settings.is_daughter_project_of(settings)
    assert settings.parent is not None
