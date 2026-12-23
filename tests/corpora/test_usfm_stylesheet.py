from pathlib import Path

from machine.corpora import UsfmStylesheet
from machine.corpora.usfm_tag import UsfmStyleType, UsfmTextProperties


def test_reads_values_with_several_words_from_the_bundled_stylesheet() -> None:
    stylesheet = UsfmStylesheet("usfm.sty")

    word = stylesheet.get_tag("w")
    assert {"ip", "li1", "NEST"} <= word.occurs_under
    assert "i" not in word.occurs_under
    assert len(word.occurs_under) > 50
    assert UsfmTextProperties.VERNACULAR in word.text_properties
    assert UsfmTextProperties.PUBLISHABLE in word.text_properties
    assert [(a.name, a.is_required) for a in word.attributes] == [
        ("lemma", False),
        ("strong", False),
        ("srcloc", False),
    ]
    assert word.default_attribute_name == "lemma"

    figure = stylesheet.get_tag("fig")
    assert [a.name for a in figure.attributes] == ["src", "size", "ref", "alt", "loc", "copy"]
    assert [a.name for a in figure.attributes if a.is_required] == ["src", "size", "ref"]
    assert figure.default_attribute_name is None


def test_reads_a_custom_stylesheet_with_several_words(tmp_path: Path) -> None:
    path = tmp_path / "custom.sty"
    path.write_text(
        "\\Marker zz\n\\Endmarker zz*\n\\Name zz - Test\n\\OccursUnder p  q\tm\n\\TextProperties publishable vernacular\n"
        "\\StyleType Character\n\\Attributes a ?b ?c\n",
        encoding="utf-8",
    )
    stylesheet = UsfmStylesheet("usfm.sty", path)
    tag = stylesheet.get_tag("zz")
    assert tag.occurs_under == {"p", "q", "m"}
    assert UsfmTextProperties.VERNACULAR in tag.text_properties
    assert [a.name for a in tag.attributes] == ["a", "b", "c"]
    assert tag.default_attribute_name == "a"


def test_deletes_marker_and_end_marker_in_custom_stylesheet(tmp_path: Path) -> None:
    base = UsfmStylesheet("usfm.sty")
    assert base.get_tag("nd").style_type is UsfmStyleType.CHARACTER
    assert base.get_tag("nd*").style_type is UsfmStyleType.END

    path = tmp_path / "custom.sty"
    path.write_text("\\Marker nd -\n", encoding="utf-8")
    stylesheet = UsfmStylesheet("usfm.sty", path)

    assert stylesheet.get_tag("nd").style_type is UsfmStyleType.UNKNOWN
    assert stylesheet.get_tag("nd*").style_type is UsfmStyleType.UNKNOWN
    assert stylesheet.get_tag("w").style_type is UsfmStyleType.CHARACTER
