from io import StringIO
from typing import List, Optional, Tuple

from pytest import raises
from testutils.corpora_test_helpers import USFM_MISMATCH_ID_PROJECT_PATH, USFM_TEST_PROJECT_PATH

from machine.corpora import (
    ParatextTextCorpus,
    ScriptureTextCorpus,
    UsfmMemoryText,
    UsfmStylesheet,
    create_versification_ref_corpus,
    extract_scripture_corpus,
)
from machine.scripture import ENGLISH_VERSIFICATION, ORIGINAL_VERSIFICATION, VerseRef, Versification


def test_extract_scripture_corpus() -> None:
    corpus = ParatextTextCorpus(USFM_TEST_PROJECT_PATH, include_all_text=True)

    lines = list(extract_scripture_corpus(corpus))
    assert len(lines) == 41899

    text, orig_vref, corpus_vref = lines[0]
    assert text == ""
    assert orig_vref.exact_equals(VerseRef.from_string("GEN 1:1", ORIGINAL_VERSIFICATION))
    assert corpus_vref is not None and corpus_vref.exact_equals(VerseRef.from_string("GEN 1:1", corpus.versification))

    text, orig_vref, corpus_vref = lines[3167]
    assert text == "Chapter fourteen, verse fifty-five. Segment b."
    assert orig_vref.exact_equals(VerseRef.from_string("LEV 14:56", ORIGINAL_VERSIFICATION))
    assert corpus_vref is not None and corpus_vref.exact_equals(VerseRef.from_string("LEV 14:55", corpus.versification))

    text, orig_vref, corpus_vref = lines[10726]
    assert text == "Chapter twelve, verses three through seven."
    assert orig_vref.exact_equals(VerseRef.from_string("1CH 12:3", ORIGINAL_VERSIFICATION))
    assert corpus_vref is not None and corpus_vref.exact_equals(VerseRef.from_string("1CH 12:3", corpus.versification))

    text, orig_vref, corpus_vref = lines[10727]
    assert text == "<range>"
    assert orig_vref.exact_equals(VerseRef.from_string("1CH 12:4", ORIGINAL_VERSIFICATION))
    assert corpus_vref is not None and corpus_vref.exact_equals(VerseRef.from_string("1CH 12:4", corpus.versification))

    text, orig_vref, corpus_vref = lines[10731]
    assert text == "<range>"
    assert orig_vref.exact_equals(VerseRef.from_string("1CH 12:8", ORIGINAL_VERSIFICATION))
    assert corpus_vref is not None and corpus_vref.exact_equals(VerseRef.from_string("1CH 12:7", corpus.versification))

    text, orig_vref, corpus_vref = lines[10732]
    assert text == "Chapter twelve, verse eight."
    assert orig_vref.exact_equals(VerseRef.from_string("1CH 12:9", ORIGINAL_VERSIFICATION))
    assert corpus_vref is not None and corpus_vref.exact_equals(VerseRef.from_string("1CH 12:8", corpus.versification))

    text, orig_vref, corpus_vref = lines[23213]
    assert text == "Chapter one, verse one."
    assert orig_vref.exact_equals(VerseRef.from_string("MAT 1:1", ORIGINAL_VERSIFICATION))
    assert corpus_vref is not None and corpus_vref.exact_equals(VerseRef.from_string("MAT 1:1", corpus.versification))

    text, orig_vref, corpus_vref = lines[23240]
    assert text == "<range>"
    assert orig_vref.exact_equals(VerseRef.from_string("MAT 2:3", ORIGINAL_VERSIFICATION))
    assert corpus_vref is not None and corpus_vref.exact_equals(VerseRef.from_string("MAT 2:3", corpus.versification))

    text, orig_vref, corpus_vref = lines[23248]
    assert text == ""
    assert orig_vref.exact_equals(VerseRef.from_string("MAT 2:11", ORIGINAL_VERSIFICATION))
    assert corpus_vref is not None and corpus_vref.exact_equals(VerseRef.from_string("MAT 2:11", corpus.versification))

    text, orig_vref, corpus_vref = lines[23249]
    assert text == ""
    assert orig_vref.exact_equals(VerseRef.from_string("MAT 2:12", ORIGINAL_VERSIFICATION))
    assert corpus_vref is not None and corpus_vref.exact_equals(VerseRef.from_string("MAT 2:12", corpus.versification))


def test_extract_scripture_corpus_double_mapping() -> None:
    versification = create_gen_14_double_mapping_versification()
    lines = extract_usfm(
        "GEN",
        r"""\id GEN
\c 14
\p
\v 7 seven
\v 8 eight-and-nine
\v 9 ten-first-half
\v 10 ten-second-half
\v 11 eleven
""",
        versification,
    )

    assert_lines(
        lines,
        [
            ("seven", "GEN 14:7", "GEN 14:7"),
            ("eight-and-nine", "GEN 14:8", "GEN 14:8"),
            ("", "GEN 14:9", "GEN 14:8"),
            ("ten-first-half ten-second-half", "GEN 14:10", "GEN 14:9-10"),
            ("eleven", "GEN 14:11", "GEN 14:11"),
        ],
        versification,
    )
    assert [(orig_vref.chapter_num, orig_vref.verse_num) for text, orig_vref, _ in lines if text != ""] == [
        (14, 7),
        (14, 8),
        (14, 10),
        (14, 11),
    ]


def test_extract_scripture_corpus_double_mapping_in_verse_range() -> None:
    versification = create_gen_14_double_mapping_versification()
    lines = extract_usfm(
        "GEN",
        r"""\id GEN
\c 14
\p
\v 7-9 seven-to-nine
\v 10 ten
\v 11 eleven
""",
        versification,
    )

    assert_lines(
        lines,
        [
            ("seven-to-nine", "GEN 14:7", "GEN 14:7"),
            ("<range>", "GEN 14:8", "GEN 14:8"),
            ("<range>", "GEN 14:9", "GEN 14:8"),
            ("ten", "GEN 14:10", "GEN 14:9-10"),
            ("eleven", "GEN 14:11", "GEN 14:11"),
        ],
        versification,
    )


def test_extract_scripture_corpus_english_double_mapping_in_verse_range() -> None:
    # English 1CH 12:4 holds Original 12:4-5.
    lines = extract_usfm(
        "1CH",
        r"""\id 1CH
\c 12
\p
\v 3-7 three-to-seven
\v 8 eight
""",
        ENGLISH_VERSIFICATION,
    )

    assert_lines(
        lines,
        [
            ("three-to-seven", "1CH 12:3", "1CH 12:3"),
            ("<range>", "1CH 12:4", "1CH 12:4"),
            ("<range>", "1CH 12:5", "1CH 12:4"),
            ("<range>", "1CH 12:6", "1CH 12:5"),
            ("<range>", "1CH 12:7", "1CH 12:6"),
            ("<range>", "1CH 12:8", "1CH 12:7"),
            ("eight", "1CH 12:9", "1CH 12:8"),
        ],
        ENGLISH_VERSIFICATION,
    )


def test_extract_scripture_corpus_english_double_mapping_not_duplicated() -> None:
    lines = extract_usfm(
        "1CH",
        r"""\id 1CH
\c 12
\p
\v 3 three
\v 4 four
\v 5 five
""",
        ENGLISH_VERSIFICATION,
    )

    assert_lines(
        lines,
        [
            ("three", "1CH 12:3", "1CH 12:3"),
            ("", "1CH 12:4", "1CH 12:4"),
            ("four", "1CH 12:5", "1CH 12:4"),
            ("five", "1CH 12:6", "1CH 12:5"),
        ],
        ENGLISH_VERSIFICATION,
    )


def test_extract_scripture_corpus_mismatch_id() -> None:
    corpus = ParatextTextCorpus(USFM_MISMATCH_ID_PROJECT_PATH, include_all_text=True)

    with raises(
        RuntimeError,
        match=r"An error occurred while parsing the text 'JDG' in project mismatch_id. "
        r"Verse: JUD 1:0, line: 1, character: 1, error: 'The \\id marker JUD does not match the text id JDG.'",
    ):
        list(extract_scripture_corpus(corpus))


def create_gen_14_double_mapping_versification() -> Versification:
    # Custom 14:8 holds Original 14:8-9; custom 14:9 and 14:10 together hold Original 14:10.
    return Versification.parse(
        StringIO("GEN 14:8 = GEN 14:9\nGEN 14:8 = GEN 14:8\nGEN 14:9 = GEN 14:10\nGEN 14:10 = GEN 14:10\n"),
        "custom.vrs",
        Versification("custom", "custom.vrs", ORIGINAL_VERSIFICATION),
        "custom",
    )


def extract_usfm(book: str, usfm: str, versification: Versification) -> List[Tuple[str, VerseRef, Optional[VerseRef]]]:
    corpus = ScriptureTextCorpus(
        versification, [UsfmMemoryText(UsfmStylesheet("usfm.sty"), "utf-8", book, usfm, versification)]
    )
    with extract_scripture_corpus(corpus, create_versification_ref_corpus().filter_texts([book])) as rows:
        return list(rows)


def assert_lines(
    lines: List[Tuple[str, VerseRef, Optional[VerseRef]]],
    expected: List[Tuple[str, str, str]],
    versification: Versification,
) -> None:
    first = VerseRef.from_string(expected[0][1], ORIGINAL_VERSIFICATION)
    start = next(i for i, (_, orig_vref, _) in enumerate(lines) if orig_vref.exact_equals(first))
    assert len(lines) >= start + len(expected)
    for (text, orig_vref, corpus_vref), (expected_text, expected_orig, expected_corpus) in zip(lines[start:], expected):
        assert text == expected_text, expected_orig
        assert orig_vref.exact_equals(VerseRef.from_string(expected_orig, ORIGINAL_VERSIFICATION)), expected_orig
        assert corpus_vref is not None, expected_orig
        assert corpus_vref.exact_equals(VerseRef.from_string(expected_corpus, versification)), expected_orig
