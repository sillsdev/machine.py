from pathlib import Path
from typing import List, Sequence

import pytest

from machine.corpora import UsfmMemoryText, UsfmStylesheet, UsfmTokenizer
from machine.corpora.usfm_tag import UsfmStyleType, UsfmTextProperties, UsfmTextType
from machine.corpora.usfm_token import UsfmToken, UsfmTokenType

SHEETS = ["usfm.sty", "usfm_sb.sty"]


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


@pytest.mark.parametrize("sheet", SHEETS)
@pytest.mark.parametrize("marker", ["ef", "efe", "ex"])
def test_extended_notes_are_notes(sheet: str, marker: str) -> None:
    tag = UsfmStylesheet(sheet).get_tag(marker)
    assert tag.style_type == UsfmStyleType.NOTE
    assert tag.text_type == UsfmTextType.NOTE_TEXT
    assert tag.end_marker == marker + "*"


@pytest.mark.parametrize("sheet", SHEETS)
@pytest.mark.parametrize("marker", ["efm", "cat"])
def test_extended_characters_are_characters(sheet: str, marker: str) -> None:
    tag = UsfmStylesheet(sheet).get_tag(marker)
    assert tag.style_type == UsfmStyleType.CHARACTER
    assert tag.end_marker == marker + "*"


@pytest.mark.parametrize("sheet", SHEETS)
@pytest.mark.parametrize("marker", ["esb", "esbe", "ipc", "mi1", "mi2", "mi3", "mi4"])
def test_extended_paragraphs_are_paragraphs(sheet: str, marker: str) -> None:
    assert UsfmStylesheet(sheet).get_tag(marker).style_type == UsfmStyleType.PARAGRAPH


def test_centred_introduction_and_margin_paragraph_text_types() -> None:
    stylesheet = UsfmStylesheet("usfm.sty")
    assert stylesheet.get_tag("ipc").text_type == UsfmTextType.OTHER
    assert stylesheet.get_tag("mi3").text_type == UsfmTextType.VERSE_TEXT
    assert stylesheet.get_tag("esb").text_type == UsfmTextType.OTHER


@pytest.mark.parametrize("sheet", SHEETS)
def test_table_cells_six_to_twelve(sheet: str) -> None:
    stylesheet = UsfmStylesheet(sheet)
    for family in ["th", "thr", "thc", "tc", "tcr", "tcc"]:
        for column in range(6, 13):
            tag = stylesheet.get_tag(f"{family}{column}")
            assert tag.style_type == UsfmStyleType.CHARACTER, f"{family}{column}"
            assert tag.text_type == UsfmTextType.VERSE_TEXT, f"{family}{column}"


@pytest.mark.parametrize("sheet", SHEETS)
def test_milestones(sheet: str) -> None:
    stylesheet = UsfmStylesheet(sheet)
    assert stylesheet.get_tag("ts").style_type == UsfmStyleType.MILESTONE
    start = stylesheet.get_tag("ts-s")
    assert start.style_type == UsfmStyleType.MILESTONE
    assert start.end_marker == "ts-e"
    assert {a.name for a in start.attributes} == {"sid", "eid"}
    quote = stylesheet.get_tag("qt3-s")
    assert quote.end_marker == "qt3-e"
    assert quote.default_attribute_name == "who"
    assert {a.name for a in quote.attributes} == {"who", "sid", "eid"}


def test_tokenize_extended_notes_close_explicitly() -> None:
    tokens = _tokenize(r"\p \v 1 Before \ef + \fr 1.1 \ft Study text\ef* middle \ex - \xo 1.1 \xt Gen 1.2\ex* after")

    notes = [t for t in tokens if t.type == UsfmTokenType.NOTE]
    assert [t.marker for t in notes] == ["ef", "ex"]
    assert [t.end_marker for t in notes] == ["ef*", "ex*"]
    ends = [t.marker for t in tokens if t.type == UsfmTokenType.END]
    assert "ef*" in ends
    assert "ex*" in ends


def test_extended_note_text_is_not_verse_text() -> None:
    rows = _get_rows(
        r"""\id MAT - Test
\c 1
\p
\v 1 Before \ef + \fr 1.1 \ft Study text\ef* middle \efe - \ft Study end text\efe* \ex + \xo 1.1 \xt Gen 1.2\ex* after
"""
    )
    assert [r.text for r in rows] == ["Before middle after"]


def test_milestones_with_attributes() -> None:
    rows = _get_rows(
        r"""\id MAT - Test
\c 1
\p
\v 1 \ts-s |sid="t1"\*First \qt2-s |sid="q1" who="Jesus"\*said\qt2-e |eid="q1"\* it.\ts-e |eid="t1"\*
\ts\*
\v 2 Second.
"""
    )
    assert [r.text for r in rows] == ["First said it.", "Second."]

    tokens = _tokenize(r'\p \v 1 \qt2-s |sid="q1" who="Jesus"\*said\qt2-e |eid="q1"\* \ts\*')
    start = next(t for t in tokens if t.marker == "qt2-s")
    assert start.type == UsfmTokenType.MILESTONE
    assert [(a.name, a.value) for a in start.attributes or []] == [("sid", "q1"), ("who", "Jesus")]
    assert next(t for t in tokens if t.marker == "qt2-e").type == UsfmTokenType.MILESTONE_END
    assert next(t for t in tokens if t.marker == "ts").type == UsfmTokenType.MILESTONE


def test_sidebar() -> None:
    rows = _get_rows(
        r"""\id MAT - Test
\c 1
\p
\v 1 Verse text.
\esb \cat people\cat*
\ms Sidebar heading
\p Sidebar text.
\esbe
\p
\v 2 More text.
"""
    )
    assert [r.text for r in rows] == ["Verse text.", "More text."]


def test_table_cells_six_to_twelve_in_text() -> None:
    rows = _get_rows(
        r"""\id MAT - Test
\c 1
\p
\v 1 Intro
\tr \th6 a \thr7 b \thc8 c \th12 d
\tr \tc6 e \tcr9 f \tcc10 g \tc11 h \tcc12 i
\p
\v 2 Next
"""
    )
    assert [r.text for r in rows] == ["Intro a b c d e f g h i", "Next"]
    characters = [t.marker for t in _tokenize(r"\tr \th6 a \tc12 b") if t.type == UsfmTokenType.CHARACTER]
    assert characters == ["th6", "tc12"]


def test_project_sheet_wins_over_bundled_sheet(tmp_path: Path) -> None:
    project_sheet = tmp_path / "usfm.sty"
    project_sheet.write_text(
        "\\Marker p\n\\Name p - Paragraph\n\\StyleType Paragraph\n\\TextType VerseText\n"
        "\\TextProperties paragraph publishable vernacular\n\n"
        "\\Marker ef\n\\Endmarker ef*\n\\Name ef - project copy\n\\StyleType Character\n"
        "\\TextType VerseText\n\\TextProperties publishable vernacular\n",
        encoding="utf-8",
    )

    stylesheet = UsfmStylesheet(project_sheet)

    assert stylesheet.get_tag("ef").style_type == UsfmStyleType.CHARACTER
    assert stylesheet.get_tag("ef").text_type == UsfmTextType.VERSE_TEXT
    assert stylesheet.get_tag("esb").style_type == UsfmStyleType.UNKNOWN
    assert stylesheet.get_tag("th6").style_type == UsfmStyleType.UNKNOWN


def test_custom_sheet_overrides_added_entries(tmp_path: Path) -> None:
    custom_sheet = tmp_path / "custom.sty"
    custom_sheet.write_text(
        "\\Marker ef\n\\TextType VerseText\n\n\\Marker mi1 -\n\n"
        "\\Marker esb\n\\StyleType Character\n\\Endmarker esb*\n\n"
        "\\Marker zproject\n\\StyleType Paragraph\n\\TextType Other\n",
        encoding="utf-8",
    )

    stylesheet = UsfmStylesheet("usfm.sty", custom_sheet)

    ef = stylesheet.get_tag("ef")
    assert ef.text_type == UsfmTextType.VERSE_TEXT
    assert ef.style_type == UsfmStyleType.NOTE
    assert ef.end_marker == "ef*"
    assert stylesheet.get_tag("mi1").style_type == UsfmStyleType.UNKNOWN
    assert stylesheet.get_tag("esb").style_type == UsfmStyleType.CHARACTER
    assert stylesheet.get_tag("mi2").style_type == UsfmStyleType.PARAGRAPH
    assert stylesheet.get_tag("zproject").style_type == UsfmStyleType.PARAGRAPH


def _tokenize(usfm: str) -> Sequence[UsfmToken]:
    return UsfmTokenizer().tokenize(usfm)


def _get_rows(usfm: str) -> List:
    text = UsfmMemoryText(UsfmStylesheet("usfm.sty"), "utf-8", "MAT", usfm.strip().replace("\r\n", "\n") + "\r\n")
    return list(text.get_rows())
