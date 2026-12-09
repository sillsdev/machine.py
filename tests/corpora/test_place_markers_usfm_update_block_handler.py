import logging
from typing import List, Optional, Sequence

from pytest import LogCaptureFixture, raises

from machine.corpora import (
    AlignedWordPair,
    PlaceMarkersAlignmentInfo,
    PlaceMarkersUsfmUpdateBlockHandler,
    ScriptureRef,
    UpdateUsfmMarkerBehavior,
    UpdateUsfmParserHandler,
    UpdateUsfmRow,
    UpdateUsfmTextBehavior,
    UsfmUpdateBlock,
    UsfmUpdateBlockHandler,
    UsfmUpdateBlockRow,
    parse_usfm,
)
from machine.corpora.place_markers_usfm_update_block_handler import _get_block_alignment_info, _get_row_alignment_infos
from machine.corpora.usfm_update_block_handler import UsfmUpdateBlockHandlerError
from machine.tokenization import LatinWordTokenizer
from machine.translation import WordAlignmentMatrix

TOKENIZER = LatinWordTokenizer()


def test_paragraph_markers() -> None:
    source = "This is the first paragraph. This text is in English, and this test is for paragraph markers."
    pretranslation = "Este es el primer párrafo. Este texto está en inglés y esta prueba es para marcadores de párrafo."
    align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize(source)],
        translation_tokens=[t for t in TOKENIZER.tokenize(pretranslation)],
        alignment=to_word_alignment_matrix(
            "0-0 1-1 2-2 3-3 4-4 5-5 6-6 7-7 8-8 9-9 10-10 12-11 13-12 14-13 15-14 16-15 17-18 18-16 19-19"
        ),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.STRIP,
    )
    rows = [UpdateUsfmRow(scr_ref("MAT 1:1"), str(pretranslation), {"alignment_info": align_info})]
    usfm = r"""\id MAT
\c 1
\v 1 This is the first paragraph.
\p This text is in English,
\p and this test is for paragraph markers.
"""

    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 Este es el primer párrafo.
\p Este texto está en inglés
\p y esta prueba es para marcadores de párrafo.
"""
    assert_usfm_equals(target, result)


def test_style_markers() -> None:
    source = "This is the first sentence. This text is in English, and this test is for style markers."
    pretranslation = "Esta es la primera oración. Este texto está en inglés y esta prueba es para marcadores de estilo."
    align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize(source)],
        translation_tokens=[t for t in TOKENIZER.tokenize(pretranslation)],
        alignment=to_word_alignment_matrix(
            "0-0 1-1 2-2 3-3 4-4 5-5 6-6 7-7 8-8 9-9 10-10 12-11 13-12 14-13 15-14 16-15 17-18 18-16 19-19"
        ),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
    )
    rows = [UpdateUsfmRow(scr_ref("MAT 1:1"), str(pretranslation), metadata={"alignment_info": align_info})]
    usfm = r"""\id MAT
\c 1
\v 1 This is the \w first\w* sentence. This text is in \w English\w*, and this test is \w for\w* style markers.
"""

    target = update_usfm(
        rows,
        usfm,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 Esta es la \w primera\w* oración. Este texto está en \w inglés\w* y esta prueba es \w para\w* marcadores de estilo.
"""
    assert_usfm_equals(target, result)

    align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize(source)],
        translation_tokens=[t for t in TOKENIZER.tokenize(pretranslation)],
        alignment=to_word_alignment_matrix(
            "0-0 1-1 2-2 3-3 4-4 5-5 6-6 7-7 8-8 9-9 10-10 12-11 13-12 14-13 15-14 16-15 17-18 18-16 19-19"
        ),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.STRIP,
    )
    rows = [UpdateUsfmRow(scr_ref("MAT 1:1"), str(pretranslation), metadata={"alignment_info": align_info})]
    target = update_usfm(
        rows,
        usfm,
        style_behavior=UpdateUsfmMarkerBehavior.STRIP,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 Esta es la primera oración. Este texto está en inglés y esta prueba es para marcadores de estilo.
"""
    assert_usfm_equals(target, result)


# NOTE: Not currently updating embeds, will need to change test when we do
def test_embeds() -> None:
    rows = [
        UpdateUsfmRow(scr_ref("MAT 1:1"), "New verse 1"),
        UpdateUsfmRow(scr_ref("MAT 1:2"), "New verse 2"),
        UpdateUsfmRow(scr_ref("MAT 1:3"), "New verse 3"),
        UpdateUsfmRow(scr_ref("MAT 1:4"), "New verse 4"),
        UpdateUsfmRow(scr_ref("MAT 1:4/1:f"), "New embed text"),
        UpdateUsfmRow(scr_ref("MAT 1:5"), "New verse 5"),
        UpdateUsfmRow(scr_ref("MAT 1:6"), "New verse 6"),
        UpdateUsfmRow(scr_ref("MAT 1:6/1:f"), "New verse 6 embed text"),
    ]
    usfm = r"""\id MAT
\c 1
\v 1 \f \fr 1.1 \ft Some note \f*Start of sentence embed
\v 2 Middle of sentence \f \fr 1.2 \ft Some other note \f*embed
\v 3 End of sentence embed\f \fr 1.3 \ft A third note \f*
\v 4 Updated embed\f \fr 1.4 \ft A fourth note \f*
\v 5 Embed with style markers \f \fr 1.5 \ft A \+w stylish\+w* note \f*
\v 6 Updated embed with style markers \f \fr 1.6 \ft Another \+w stylish\+w* note \f*
"""

    target = update_usfm(
        rows,
        usfm,
        embed_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 New verse 1 \f \fr 1.1 \ft Some note \f*
\v 2 New verse 2 \f \fr 1.2 \ft Some other note \f*
\v 3 New verse 3 \f \fr 1.3 \ft A third note \f*
\v 4 New verse 4 \f \fr 1.4 \ft A fourth note \f*
\v 5 New verse 5 \f \fr 1.5 \ft A \+w stylish\+w* note \f*
\v 6 New verse 6 \f \fr 1.6 \ft Another \+w stylish\+w* note \f*
"""
    assert_usfm_equals(target, result)

    target = update_usfm(
        rows,
        usfm,
        embed_behavior=UpdateUsfmMarkerBehavior.STRIP,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 New verse 1
\v 2 New verse 2
\v 3 New verse 3
\v 4 New verse 4
\v 5 New verse 5
\v 6 New verse 6
"""
    assert_usfm_equals(target, result)


def test_trailing_empty_paragraphs() -> None:
    rows = [
        UpdateUsfmRow(
            scr_ref("MAT 1:1"),
            "New verse 1",
            metadata={
                "alignment_info": PlaceMarkersAlignmentInfo(
                    source_tokens=["Verse", "1"],
                    translation_tokens=["New", "verse", "1"],
                    alignment=to_word_alignment_matrix("0-1 1-2"),
                    paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
                    style_behavior=UpdateUsfmMarkerBehavior.STRIP,
                )
            },
        )
    ]
    usfm = r"""\id MAT
\c 1
\v 1 \f embed 1 \f*Verse 1
\p
\b
\q1 \f embed 2 \f*
"""

    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 New verse 1 \f embed 1 \f*\f embed 2 \f*
\p
\b
\q1
"""
    assert_usfm_equals(target, result)


def test_headers() -> None:
    rows = [
        UpdateUsfmRow(
            scr_ref("MAT 1:1"),
            "X Y Z",
            metadata={
                "alignment_info": PlaceMarkersAlignmentInfo(
                    source_tokens=["A", "B", "C"],
                    translation_tokens=["X", "Y", "Z"],
                    alignment=to_word_alignment_matrix("0-0 1-1 2-2"),
                    paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
                    style_behavior=UpdateUsfmMarkerBehavior.STRIP,
                )
            },
        ),
        UpdateUsfmRow(
            scr_ref("MAT 1:2"),
            "X",
            metadata={
                "alignment_info": PlaceMarkersAlignmentInfo(
                    source_tokens=["A"],
                    translation_tokens=["X"],
                    alignment=to_word_alignment_matrix("0-0"),
                    paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
                    style_behavior=UpdateUsfmMarkerBehavior.STRIP,
                )
            },
        ),
        UpdateUsfmRow(scr_ref("MAT 1:3"), "Y"),
        UpdateUsfmRow(scr_ref("MAT 1:3/1:s1"), "Updated header"),
    ]
    usfm = r"""\id MAT
\c 1
\s1 Start of chapter header
\p
\v 1 A
\p B
\s1 Mid-verse header
\p C
\s1 Header between verse text and empty end-of-verse paragraphs
\p
\p
\p
\s1 Header after all verse paragraphs
\p
\v 2 A
\s1 Header followed by a reference
\r (reference)
\p
\v 3 B
\s1 Header to be updated
"""

    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\s1 Start of chapter header
\p
\v 1 X
\p Y
\s1 Mid-verse header
\p Z
\s1 Header between verse text and empty end-of-verse paragraphs
\p
\p
\p
\s1 Header after all verse paragraphs
\p
\v 2 X
\s1 Header followed by a reference
\r (reference)
\p
\v 3 Y
\s1 Updated header
"""
    assert_usfm_equals(target, result)


def test_consecutive_markers() -> None:
    rows = [
        UpdateUsfmRow(
            scr_ref("MAT 1:1"),
            "New verse 1 WORD",
            metadata={
                "alignment_info": PlaceMarkersAlignmentInfo(
                    source_tokens=["Old", "verse", "1", "word"],
                    translation_tokens=["New", "verse", "1", "WORD"],
                    alignment=to_word_alignment_matrix("0-0 1-1 2-2 3-3"),
                    paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
                    style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
                )
            },
        )
    ]
    usfm = r"""\id MAT
\c 1
\v 1 Old verse 1
\p \qt \+w word\+w*\qt*
"""

    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 New verse 1
\p \qt \+w WORD\+w*\qt*
"""
    assert_usfm_equals(target, result)


def test_verse_ranges() -> None:
    rows = [
        UpdateUsfmRow(
            [ScriptureRef.parse(f"MAT 1:{i}") for i in range(1, 6)],
            "New verse range text new paragraph 2",
            metadata={
                "alignment_info": PlaceMarkersAlignmentInfo(
                    source_tokens=["Verse", "range", "old", "paragraph", "2"],
                    translation_tokens=["New", "verse", "range", "text", "new", "paragraph", "2"],
                    alignment=to_word_alignment_matrix("0-1 1-2 2-4 3-5 4-6"),
                    paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
                    style_behavior=UpdateUsfmMarkerBehavior.STRIP,
                )
            },
        )
    ]
    usfm = r"""\id MAT
\c 1
\v 1-5 Verse range
\p old paragraph 2
"""

    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1-5 New verse range text
\p new paragraph 2
"""
    assert_usfm_equals(target, result)


def test_no_update() -> None:
    # Strip paragraphs
    rows = [
        UpdateUsfmRow(
            scr_ref("MAT 1:1"),
            "New paragraph 1 New paragraph 2",
            metadata={
                "alignment_info": PlaceMarkersAlignmentInfo(
                    source_tokens=["Old", "paragraph", "1", "Old", "paragraph", "2"],
                    translation_tokens=["New", "paragraph", "1", "New", "paragraph", "2"],
                    alignment=to_word_alignment_matrix("0-0 1-1 2-2 3-3 4-4 5-5"),
                    paragraph_behavior=UpdateUsfmMarkerBehavior.STRIP,
                    style_behavior=UpdateUsfmMarkerBehavior.STRIP,
                )
            },
        )
    ]
    usfm = r"""\id MAT
\c 1
\v 1 Old paragraph 1
\p Old paragraph 2
"""

    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.STRIP,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 New paragraph 1 New paragraph 2
"""
    assert_usfm_equals(target, result)

    # No alignment
    rows = [
        UpdateUsfmRow(
            scr_ref("MAT 1:1"),
            "New paragraph 1 New paragraph 2",
            metadata={
                "alignment_info": PlaceMarkersAlignmentInfo(
                    source_tokens=[],
                    translation_tokens=[],
                    alignment=to_word_alignment_matrix(""),
                    paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
                    style_behavior=UpdateUsfmMarkerBehavior.STRIP,
                )
            },
        )
    ]

    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 New paragraph 1 New paragraph 2
\p
"""
    assert_usfm_equals(target, result)

    # No text update
    rows = []
    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 Old paragraph 1
\p Old paragraph 2
"""
    assert_usfm_equals(target, result)


def test_split_tokens() -> None:
    rows = [
        UpdateUsfmRow(
            scr_ref("MAT 1:1"),
            "words split words split words split",
            metadata={
                "alignment_info": PlaceMarkersAlignmentInfo(
                    source_tokens=["words", "split", "words", "split", "words", "split"],
                    translation_tokens=["words", "split", "words", "split", "words", "split"],
                    alignment=to_word_alignment_matrix("0-0 1-1 2-2 3-3 4-4 5-5"),
                    paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
                    style_behavior=UpdateUsfmMarkerBehavior.STRIP,
                )
            },
        )
    ]
    usfm = r"""\id MAT
\c 1
\v 1 words spl
\p it words spl
\p it words split
"""

    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 words split
\p words split
\p words split
"""
    assert_usfm_equals(target, result)


def test_no_text() -> None:
    rows = [
        UpdateUsfmRow(
            scr_ref("MAT 1:1"),
            "",
            metadata={
                "alignment_info": PlaceMarkersAlignmentInfo(
                    source_tokens=[],
                    translation_tokens=[],
                    alignment=to_word_alignment_matrix(""),
                    paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
                    style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
                )
            },
        )
    ]
    usfm = r"""\id MAT
\c 1
\v 1 \w \w*
"""

    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1  \w \w*
"""
    assert_usfm_equals(target, result)


def test_consecutive_substring() -> None:
    rows = [
        UpdateUsfmRow(
            scr_ref("MAT 1:1"),
            "string ring",
            metadata={
                "alignment_info": PlaceMarkersAlignmentInfo(
                    source_tokens=["string", "ring"],
                    translation_tokens=["string", "ring"],
                    alignment=to_word_alignment_matrix("0-0 1-1"),
                    paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
                    style_behavior=UpdateUsfmMarkerBehavior.STRIP,
                )
            },
        )
    ]
    usfm = r"""\id MAT
\c 1
\v 1 string
\p ring
"""

    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 string
\p ring
"""
    assert_usfm_equals(target, result)


def test_verses_out_of_order() -> None:
    rows = [
        UpdateUsfmRow(
            scr_ref("MAT 1:1"),
            "new verse 1 new paragraph 2",
            metadata={
                "alignment_info": PlaceMarkersAlignmentInfo(
                    source_tokens=["verse", "1", "paragraph", "2"],
                    translation_tokens=["new", "verse", "1", "new", "paragraph", "2"],
                    alignment=to_word_alignment_matrix("0-1 1-2 2-4 3-5"),
                    paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
                    style_behavior=UpdateUsfmMarkerBehavior.STRIP,
                )
            },
        ),
        UpdateUsfmRow(
            scr_ref("MAT 1:2"),
            "new verse 2",
            metadata={
                "alignment_info": PlaceMarkersAlignmentInfo(
                    source_tokens=["verse", "2"],
                    translation_tokens=["new", "verse", "2"],
                    alignment=to_word_alignment_matrix("0-1 1-2"),
                    paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
                    style_behavior=UpdateUsfmMarkerBehavior.STRIP,
                )
            },
        ),
    ]
    usfm = r"""\id MAT
\c 1
\v 2 verse 2
\v 1 verse 1
\p paragraph 2
"""

    target = update_usfm(
        rows,
        usfm,
        text_behavior=UpdateUsfmTextBehavior.STRIP_EXISTING,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 2 new verse 2
\v 1 new verse 1
\p new paragraph 2
"""
    assert_usfm_equals(target, result)


def test_strip_paragraphs_with_header() -> None:
    rows = [
        UpdateUsfmRow(
            scr_ref("MAT 1:1"),
            "new verse 1 new paragraph 2",
            metadata={
                "alignment_info": PlaceMarkersAlignmentInfo(
                    source_tokens=["verse", "1", "paragraph", "2"],
                    translation_tokens=["new", "verse", "1", "new", "paragraph", "2"],
                    alignment=to_word_alignment_matrix("0-1 1-2 2-4 3-5"),
                    paragraph_behavior=UpdateUsfmMarkerBehavior.STRIP,
                    style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
                )
            },
        )
    ]
    usfm = r"""\id MAT
\c 1
\v 1 verse 1
\s header
\p paragraph 2
\v 2 verse 2
"""

    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.STRIP,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 new verse 1 new paragraph 2
\s header
\p
\v 2 verse 2
"""
    assert_usfm_equals(target, result)


def test_support_verse_zero():
    # Note: Verse 0 has an empty paragraph as the paragraph occurs before verse text,
    # so is not included in the verse text as it is for the paragraphs for the other verses.
    rows = [
        UpdateUsfmRow(scr_ref("MAT 1:0"), "New verse 0"),
        UpdateUsfmRow(scr_ref("MAT 1:0/1:mt"), "New book header"),
        UpdateUsfmRow(scr_ref("MAT 1:0/2:s"), "New chapter header"),
        UpdateUsfmRow(scr_ref("MAT 1:0/3:p"), ""),
        UpdateUsfmRow(scr_ref("MAT 1:0/4:ms"), "New major section header"),
        UpdateUsfmRow(scr_ref("MAT 1:0/5:s"), "New section header 1"),
        UpdateUsfmRow(scr_ref("MAT 1:1"), "New verse 1"),
        UpdateUsfmRow(scr_ref("MAT 1:1/1:s"), "New section header 2"),
        UpdateUsfmRow(scr_ref("MAT 1:2"), "New verse 2"),
        UpdateUsfmRow(scr_ref("MAT 1:3"), "New verse 3"),
    ]
    usfm = r"""\id MAT
\mt Old book header
\c 1
\s Old chapter header
\p
\v 0 Old verse 0
\ms Old major section header
\s Old section header 1
\p
\v 1 Old verse 1
\s Old section header 2
\p
\v 2 Old verse 2
\v 3 Old verse 3
"""

    target = update_usfm(rows, usfm, update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()])

    result = r"""\id MAT
\mt New book header
\c 1
\s New chapter header
\p
\v 0 New verse 0
\ms New major section header
\s New section header 1
\p
\v 1 New verse 1
\s New section header 2
\p
\v 2 New verse 2
\v 3 New verse 3
"""
    assert_usfm_equals(target, result)


def test_adjustment_of_placed_paragraph_marker() -> None:
    source = "This is the first paragraph. This text is in English and this test is for paragraph markers."
    pretranslation = (
        "Este es el primer párrafo. Este texto está en inglés, y esta prueba es para marcadores de párrafo."
    )
    align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize(source)],
        translation_tokens=[t for t in TOKENIZER.tokenize(pretranslation)],
        alignment=to_word_alignment_matrix(
            "0-0 1-1 2-2 3-3 4-4 5-5 6-6 7-7 8-8 9-9 10-10 11-11 11-12 12-13 13-14 14-15 15-16 16-19 17-17 18-20"
        ),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.STRIP,
    )
    rows = [UpdateUsfmRow(scr_ref("MAT 1:1"), str(pretranslation), {"alignment_info": align_info})]
    usfm = r"""\id MAT
\c 1
\v 1 This is the first paragraph.
\p This text is in English
\p and this test is for paragraph markers.
"""

    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 Este es el primer párrafo.
\p Este texto está en inglés,
\p y esta prueba es para marcadores de párrafo.
"""
    assert_usfm_equals(target, result)


def test_unclosed_style_marker_in_non_verse_paragraph() -> None:
    # An unclosed character style is closed implicitly by the next paragraph marker, which must
    # not be pulled into the block being closed (and then dropped as part of the removed style).
    source = "(A)"
    pretranslation = "(A translated)"
    align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize(source)],
        translation_tokens=[t for t in TOKENIZER.tokenize(pretranslation)],
        alignment=to_word_alignment_matrix("0-0 1-1 2-2"),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.STRIP,
    )
    rows = [
        UpdateUsfmRow(scr_ref("PSA 119:0/1:d"), str(pretranslation), metadata={"alignment_info": align_info}),
        UpdateUsfmRow(scr_ref("PSA 119:1"), "New verse 1"),
    ]
    usfm = r"""\id PSA
\c 119
\d \bd (A)
\q1
\v 1 Verse 1
"""

    target = update_usfm(rows, usfm, update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()])
    result = r"""\id PSA
\c 119
\d (A translated)
\q1
\v 1 New verse 1
"""
    assert_usfm_equals(target, result)


def test_unmatched_end_marker() -> None:
    # A stray end marker has no matching start marker, so it is marked for removal even when
    # styles are preserved. It must not be mistaken for a marker that can be placed.
    source = "Section header"
    pretranslation = "New section header"
    align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize(source)],
        translation_tokens=[t for t in TOKENIZER.tokenize(pretranslation)],
        alignment=to_word_alignment_matrix("0-1 1-2"),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
    )
    rows = [
        UpdateUsfmRow(scr_ref("MAT 1:0/1:s"), str(pretranslation), metadata={"alignment_info": align_info}),
        UpdateUsfmRow(scr_ref("MAT 1:1"), "New verse 1"),
    ]
    usfm = r"""\id MAT
\c 1
\s Section header\it*
\p
\v 1 Verse 1
"""

    target = update_usfm(
        rows,
        usfm,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\s New section header
\p
\v 1 New verse 1
"""
    assert_usfm_equals(target, result)


def test_marker_behavior_disagrees_with_alignment_info() -> None:
    # The behaviors in the alignment info are supplied by the caller and can disagree with the
    # ones the updater was built with. The markers are already stripped, so there is nothing to
    # place and the block is left alone.
    source = "Section header"
    pretranslation = "New section header"
    align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize(source)],
        translation_tokens=[t for t in TOKENIZER.tokenize(pretranslation)],
        alignment=to_word_alignment_matrix("0-1 1-2"),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
    )
    rows = [
        UpdateUsfmRow(scr_ref("MAT 1:0/1:s"), str(pretranslation), metadata={"alignment_info": align_info}),
        UpdateUsfmRow(scr_ref("MAT 1:1"), "New verse 1"),
    ]
    usfm = r"""\id MAT
\c 1
\s Section \it header\it*
\p
\v 1 Verse 1
"""

    target = update_usfm(
        rows,
        usfm,
        style_behavior=UpdateUsfmMarkerBehavior.STRIP,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\s New section header
\p
\v 1 New verse 1
"""
    assert_usfm_equals(target, result)


def test_alignment_is_not_checked_when_alignment_info_behaviors_leave_nothing_to_place() -> None:
    # The updater keeps the paragraph marker that the info strips, and pair 1-9 is outside the tokens
    align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize("One two. Three.")],
        translation_tokens=[t for t in TOKENIZER.tokenize("Uno dos. Tres.")],
        alignment=to_word_alignment_matrix("0-0 1-9"),
        paragraph_behavior=UpdateUsfmMarkerBehavior.STRIP,
        style_behavior=UpdateUsfmMarkerBehavior.STRIP,
    )
    rows = [UpdateUsfmRow(scr_ref("MAT 1:1"), "Uno dos. Tres.", metadata={"alignment_info": align_info})]
    usfm = r"""\id MAT
\c 1
\v 1 One two.
\p Three.
"""

    target = update_usfm(rows, usfm, update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()])
    result = r"""\id MAT
\c 1
\v 1 Uno dos. Tres.
\p
"""
    assert_usfm_equals(target, result)


def test_other_elements_do_not_affect_embed_placement() -> None:
    # Attributes, milestones and the like are never transferred, so their presence must not
    # change where anything else lands - here, an embed before end-of-verse paragraph markers.
    source = "This is the first part. This is the second part."
    pretranslation = "Esta es la primera parte. Esta es la segunda parte."
    result = r"""\id MAT
\c 1
\v 1 Esta es la primera parte. Esta es la segunda parte. \f + \ft Footnote\f*
\q1
\q2
"""
    for milestone in ["", r" \ts-s\*"]:
        align_info = PlaceMarkersAlignmentInfo(
            source_tokens=[t for t in TOKENIZER.tokenize(source)],
            translation_tokens=[t for t in TOKENIZER.tokenize(pretranslation)],
            alignment=to_word_alignment_matrix("0-0 1-1 2-2 3-3 4-4 5-5 6-6 7-7 8-8 9-9 10-10"),
            paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
            style_behavior=UpdateUsfmMarkerBehavior.STRIP,
        )
        rows = [UpdateUsfmRow(scr_ref("MAT 1:1"), str(pretranslation), metadata={"alignment_info": align_info})]
        usfm = (
            "\\id MAT\n\\c 1\n"
            "\\v 1 This is the first part. This is the second part.\\f + \\ft Footnote\\f*\n"
            f"\\q1{milestone}\n\\q2\n"
        )

        target = update_usfm(rows, usfm, update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()])
        assert_usfm_equals(target, result)


def test_multiple_text_rows_in_verse_ranges_are_updated() -> None:
    # Verse ranges contain multiple text rows, which must be processed as if they were a single row
    first_align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize("This is the first part.")],
        translation_tokens=[t for t in TOKENIZER.tokenize("Esta es la primera parte.")],
        alignment=to_word_alignment_matrix("0-0 1-1 2-2 3-3 4-4 5-5"),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.STRIP,
    )
    second_align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize("This is the second part.")],
        translation_tokens=[t for t in TOKENIZER.tokenize("Esta es la segunda parte.")],
        alignment=to_word_alignment_matrix("0-0 1-1 2-2 3-3 4-4 5-5"),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.STRIP,
    )
    rows = [
        UpdateUsfmRow(scr_ref("MAT 1:1"), "Esta es la primera parte.", metadata={"alignment_info": first_align_info}),
        UpdateUsfmRow(scr_ref("MAT 1:2"), "Esta es la segunda parte.", metadata={"alignment_info": second_align_info}),
    ]
    usfm = r"""\id MAT
\c 1
\v 1-2 This is the first part.
\p This is the second part.
"""

    target = update_usfm(rows, usfm, update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()])
    result = r"""\id MAT
\c 1
\v 1-2 Esta es la primera parte.
\p Esta es la segunda parte.
"""
    assert_usfm_equals(target, result)


def test_rows_with_the_same_alignment_info_are_each_merged() -> None:
    # Rows with repeated text can share an alignment info, which still describes only one row's text
    align_info = create_alignment_info("Amen.", "Amén.", "0-0 1-1")
    rows = [
        UpdateUsfmRow(scr_ref("MAT 1:1"), "Amén.", metadata={"alignment_info": align_info}),
        UpdateUsfmRow(scr_ref("MAT 1:2"), "Amén.", metadata={"alignment_info": align_info}),
    ]
    usfm = r"""\id MAT
\c 1
\v 1-2 Amen.
\p Amen.
"""

    target = update_usfm(rows, usfm, update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()])
    result = r"""\id MAT
\c 1
\v 1-2 Amén.
\p Amén.
"""
    assert_usfm_equals(target, result)


def test_anusvara_tokenization() -> None:
    # The anusvara ("ं") is the third to last character in the update rows string
    source = (
        "Like the crushing of my bones, my enemies taunt me, while they say to me all day long, “Where is your God?”"
    )
    pretranslation = (
        '"कब च तेरु परमेश्वर?"' + " इन सवालों के मेरे दूसरे ताना मि पर मरदिन, हर बगत इन लगदु जन व मेरे सर पे ते कटदिन नह ं। "
    )
    align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize(source)],
        translation_tokens=[t for t in TOKENIZER.tokenize(pretranslation)],
        alignment=to_word_alignment_matrix(
            "0-0 1-1 2-2 3-3 4-4 5-5 6-6 7-7 8-8 9-9 10-10 11-11 12-12 13-13 14-14 15-15 16-16 17-17 18-18 19-19 20-20 "
            "21-21 22-22 23-23 24-24 24-25 25-26 26-27 26-28 26-29 27-30"
        ),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.STRIP,
    )
    rows = [UpdateUsfmRow(scr_ref("PSA 42:10"), str(pretranslation), {"alignment_info": align_info})]
    usfm = r"""\id PSA
\c 42
\q1
\v 10 Like the crushing of my bones, my enemies taunt me,
\q2 while they say to me all day long, “Where is your God?”
"""

    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id PSA
\c 42
\q1
\v 10 "कब च तेरु परमेश्वर?" इन सवालों के मेरे दूसरे
\q2 ताना मि पर मरदिन, हर बगत इन लगदु जन व मेरे सर पे ते कटदिन नह ं।
"""
    assert_usfm_equals(target, result)


def test_verse_range_with_empty_trailing_row() -> None:
    source = "This is the first part. This is the second part."
    pretranslation = "Esta es la primera parte. Esta es la segunda parte."
    align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize(source)],
        translation_tokens=[t for t in TOKENIZER.tokenize(pretranslation)],
        alignment=to_word_alignment_matrix("0-0 1-1 2-2 3-3 4-4 5-5 6-6 7-7 8-8 9-9 10-10 11-11"),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.STRIP,
    )
    empty_align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[],
        translation_tokens=[],
        alignment=to_word_alignment_matrix(""),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.STRIP,
    )
    usfm = r"""\id MAT
\c 1
\v 1-2 This is the first part.
\p This is the second part.
"""
    result = r"""\id MAT
\c 1
\v 1-2 Esta es la primera parte.
\p Esta es la segunda parte.
"""

    for empty_row in [
        UpdateUsfmRow(scr_ref("MAT 1:2"), "", metadata={"alignment_info": empty_align_info}),
        UpdateUsfmRow(scr_ref("MAT 1:2"), ""),
    ]:
        rows = [
            UpdateUsfmRow(scr_ref("MAT 1:1"), str(pretranslation), metadata={"alignment_info": align_info}),
            empty_row,
        ]
        target = update_usfm(rows, usfm, update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()])
        assert_usfm_equals(target, result)


def test_merged_alignment_shifts_later_rows_past_earlier_tokens() -> None:
    block = UsfmUpdateBlock(
        scr_ref("MAT 1:1", "MAT 1:2"),
        rows=[
            UsfmUpdateBlockRow("x y", {"alignment_info": create_alignment_info("a b", "x y", "0-0 1-1")}),
            UsfmUpdateBlockRow("z w v", {"alignment_info": create_alignment_info("c d", "z w v", "0-0 1-2")}),
        ],
    )

    alignment_info = get_alignment_info(block)

    assert alignment_info is not None
    assert alignment_info["source_tokens"] == ["a", "b", "c", "d"]
    assert alignment_info["translation_tokens"] == ["x", "y", "z", "w", "v"]
    assert alignment_info["alignment"] == WordAlignmentMatrix.from_word_pairs(4, 5, [(0, 0), (1, 1), (2, 2), (3, 4)])


def test_merged_alignment_shifts_by_token_count_rather_than_matrix_size() -> None:
    # The first row's matrix omits its unaligned final token, so it is narrower than the row's tokens
    block = UsfmUpdateBlock(
        scr_ref("MAT 1:1", "MAT 1:2"),
        rows=[
            UsfmUpdateBlockRow("x y .", {"alignment_info": create_alignment_info("a b", "x y .", "0-0 1-1")}),
            UsfmUpdateBlockRow("z w v", {"alignment_info": create_alignment_info("c d", "z w v", "0-0 1-2")}),
        ],
    )

    alignment_info = get_alignment_info(block)

    assert alignment_info is not None
    assert alignment_info["translation_tokens"] == ["x", "y", ".", "z", "w", "v"]
    assert alignment_info["alignment"] == WordAlignmentMatrix.from_word_pairs(4, 6, [(0, 0), (1, 1), (2, 3), (3, 5)])


def test_merged_alignment_ignores_rows_without_text() -> None:
    block = UsfmUpdateBlock(
        scr_ref("MAT 1:1", "MAT 1:2", "MAT 1:3"),
        rows=[
            UsfmUpdateBlockRow("x y", {"alignment_info": create_alignment_info("a b", "x y", "0-0 1-1")}),
            UsfmUpdateBlockRow(""),
            UsfmUpdateBlockRow("z w v", {"alignment_info": create_alignment_info("c d", "z w v", "0-0 1-2")}),
        ],
    )

    alignment_info = get_alignment_info(block)

    assert alignment_info is not None
    assert alignment_info["source_tokens"] == ["a", "b", "c", "d"]
    assert alignment_info["translation_tokens"] == ["x", "y", "z", "w", "v"]
    assert alignment_info["alignment"] == WordAlignmentMatrix.from_word_pairs(4, 5, [(0, 0), (1, 1), (2, 2), (3, 4)])


def test_merged_alignment_shifts_later_rows_past_rows_without_aligned_words() -> None:
    block = UsfmUpdateBlock(
        scr_ref("MAT 1:1", "MAT 1:2", "MAT 1:3"),
        rows=[
            UsfmUpdateBlockRow("x y", {"alignment_info": create_alignment_info("a b", "x y", "0-0 1-1")}),
            UsfmUpdateBlockRow("u t", {"alignment_info": create_alignment_info("e f", "u t", "")}),
            UsfmUpdateBlockRow("z w v", {"alignment_info": create_alignment_info("c d", "z w v", "0-0 1-2")}),
        ],
    )

    alignment_info = get_alignment_info(block)

    assert alignment_info is not None
    assert alignment_info["source_tokens"] == ["a", "b", "e", "f", "c", "d"]
    assert alignment_info["translation_tokens"] == ["x", "y", "u", "t", "z", "w", "v"]
    assert alignment_info["alignment"] == WordAlignmentMatrix.from_word_pairs(6, 7, [(0, 0), (1, 1), (4, 4), (5, 6)])


def test_aligned_word_pair_outside_tokens_of_single_row_is_rejected() -> None:
    block = UsfmUpdateBlock(
        scr_ref("MAT 1:1"),
        rows=[UsfmUpdateBlockRow("x y", {"alignment_info": create_alignment_info("a b", "x y", "0-0 1-5")})],
    )

    with raises(UsfmUpdateBlockHandlerError, match="1-5"):
        get_alignment_info(block)


def test_aligned_word_pair_outside_tokens_of_merged_row_is_rejected() -> None:
    block = UsfmUpdateBlock(
        scr_ref("MAT 1:1", "MAT 1:2"),
        rows=[
            UsfmUpdateBlockRow("x y", {"alignment_info": create_alignment_info("a b", "x y", "0-0 2-1")}),
            UsfmUpdateBlockRow("z w", {"alignment_info": create_alignment_info("c d", "z w", "0-0 1-1")}),
        ],
    )

    with raises(UsfmUpdateBlockHandlerError, match="2-1"):
        get_alignment_info(block)


def test_only_blocks_with_markers_warn_about_missing_alignment_info(caplog: LogCaptureFixture) -> None:
    rows = [
        UpdateUsfmRow(scr_ref("MAT 1:1"), "Uno."),
        UpdateUsfmRow(scr_ref("MAT 1:2"), "Dos. Tres."),
    ]
    usfm = r"""\id MAT
\c 1
\v 1 One.
\v 2 Two.
\p Three.
"""

    with caplog.at_level(logging.WARNING):
        update_usfm(rows, usfm, update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()])

    assert [r.getMessage() for r in caplog.records] == [
        "Markers were not placed for MAT 1:2 because a row with text has no alignment info."
    ]


def test_single_row_without_alignment_info_is_not_placed() -> None:
    rows = [UpdateUsfmRow(scr_ref("MAT 1:1"), "Esta es la primera parte. Esta es la segunda parte.")]
    usfm = r"""\id MAT
\c 1
\v 1 This is the first part.
\p This is the second part.
"""

    target = update_usfm(rows, usfm, update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()])

    result = r"""\id MAT
\c 1
\v 1 Esta es la primera parte. Esta es la segunda parte.
\p
"""
    assert_usfm_equals(target, result)


def test_aligned_row_with_row_without_alignment_info_is_not_placed() -> None:
    rows = [
        UpdateUsfmRow(
            scr_ref("MAT 1:1"),
            "Esta es la primera parte.",
            metadata={
                "alignment_info": create_alignment_info(
                    "This is the first part.", "Esta es la primera parte.", "0-0 1-1 2-2 3-3 4-4 5-5"
                )
            },
        ),
        UpdateUsfmRow(scr_ref("MAT 1:2"), "Esta es la segunda parte."),
    ]
    usfm = r"""\id MAT
\c 1
\v 1-2 This is the first part.
\p This is the second part.
"""

    target = update_usfm(rows, usfm, update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()])

    result = r"""\id MAT
\c 1
\v 1-2 Esta es la primera parte. Esta es la segunda parte.
\p
"""
    assert_usfm_equals(target, result)


def test_aligned_rows_with_row_without_alignment_info_are_not_placed() -> None:
    rows = [
        UpdateUsfmRow(
            scr_ref("MAT 1:1"),
            "Esta es la primera parte.",
            metadata={
                "alignment_info": create_alignment_info(
                    "This is the first part.", "Esta es la primera parte.", "0-0 1-1 2-2 3-3 4-4 5-5"
                )
            },
        ),
        UpdateUsfmRow(
            scr_ref("MAT 1:2"),
            "Esta es la segunda parte.",
            metadata={
                "alignment_info": create_alignment_info(
                    "This is the second part.", "Esta es la segunda parte.", "0-0 1-1 2-2 3-3 4-4 5-5"
                )
            },
        ),
        UpdateUsfmRow(scr_ref("MAT 1:3"), "Esta es la tercera parte."),
    ]
    usfm = r"""\id MAT
\c 1
\v 1-3 This is the first part.
\p This is the second part. This is the third part.
"""

    target = update_usfm(rows, usfm, update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()])

    result = r"""\id MAT
\c 1
\v 1-3 Esta es la primera parte. Esta es la segunda parte. Esta es la tercera parte.
\p
"""
    assert_usfm_equals(target, result)


def test_single_row_without_aligned_words_places_markers_at_end() -> None:
    source = "This is the first part. This is the second part."
    pretranslation = "Esta es la primera parte. Esta es la segunda parte."
    source_tokens = [t for t in TOKENIZER.tokenize(source)]
    translation_tokens = [t for t in TOKENIZER.tokenize(pretranslation)]
    align_info = PlaceMarkersAlignmentInfo(
        source_tokens=source_tokens,
        translation_tokens=translation_tokens,
        alignment=WordAlignmentMatrix.from_word_pairs(len(source_tokens), len(translation_tokens)),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
    )
    rows = [UpdateUsfmRow(scr_ref("MAT 1:1"), pretranslation, metadata={"alignment_info": align_info})]
    usfm = r"""\id MAT
\c 1
\v 1 This is the first part. \f + \ft note\f*
\p This is \w the\w* second part.
"""

    target = update_usfm(
        rows,
        usfm,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )

    result = r"""\id MAT
\c 1
\v 1 Esta es la primera parte. Esta es la segunda parte.
\p \w \w*\f + \ft note\f*
"""
    assert_usfm_equals(target, result)


def test_single_row_with_empty_alignment_matrix_places_markers_at_end() -> None:
    source = "This is the first part. This is the second part."
    pretranslation = "Esta es la primera parte. Esta es la segunda parte."
    align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize(source)],
        translation_tokens=[t for t in TOKENIZER.tokenize(pretranslation)],
        alignment=to_word_alignment_matrix(""),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
    )
    rows = [UpdateUsfmRow(scr_ref("MAT 1:1"), pretranslation, metadata={"alignment_info": align_info})]
    usfm = r"""\id MAT
\c 1
\v 1 This is the first part. \f + \ft note\f*
\p This is \w the\w* second part.
"""

    target = update_usfm(
        rows,
        usfm,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )

    result = r"""\id MAT
\c 1
\v 1 Esta es la primera parte. Esta es la segunda parte.
\p \w \w*\f + \ft note\f*
"""
    assert_usfm_equals(target, result)


def test_merged_rows_without_aligned_words_place_markers_at_end() -> None:
    first_align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize("This is the first part.")],
        translation_tokens=[t for t in TOKENIZER.tokenize("Esta es la primera parte.")],
        alignment=to_word_alignment_matrix(""),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
    )
    second_align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize("This is the second part.")],
        translation_tokens=[t for t in TOKENIZER.tokenize("Esta es la segunda parte.")],
        alignment=to_word_alignment_matrix(""),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
    )
    rows = [
        UpdateUsfmRow(scr_ref("MAT 1:1"), "Esta es la primera parte.", metadata={"alignment_info": first_align_info}),
        UpdateUsfmRow(scr_ref("MAT 1:2"), "Esta es la segunda parte.", metadata={"alignment_info": second_align_info}),
    ]
    usfm = r"""\id MAT
\c 1
\v 1-2 This is the first part. \f + \ft note\f*
\p This is \w the\w* second part.
"""

    target = update_usfm(
        rows,
        usfm,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )

    result = r"""\id MAT
\c 1
\v 1-2 Esta es la primera parte. Esta es la segunda parte.
\p \w \w*\f + \ft note\f*
"""
    assert_usfm_equals(target, result)


def test_end_style_marker_follows_start_marker() -> None:
    source = "This is the big dog."
    pretranslation = "Este es el perro grande."
    align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize(source)],
        translation_tokens=[t for t in TOKENIZER.tokenize(pretranslation)],
        alignment=to_word_alignment_matrix("0-0 1-1 2-2 3-4 4-3 5-5"),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
    )
    rows = [UpdateUsfmRow(scr_ref("MAT 1:1"), pretranslation, metadata={"alignment_info": align_info})]
    usfm = r"""\id MAT
\c 1
\v 1 This is the \w big\w* dog.
"""

    target = update_usfm(
        rows,
        usfm,
        style_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )
    result = r"""\id MAT
\c 1
\v 1 Este es el \w perro\w* grande.
"""
    assert_usfm_equals(target, result)


def scr_ref(*refs: str) -> List[ScriptureRef]:
    return [ScriptureRef.parse(ref) for ref in refs]


def get_alignment_info(block: UsfmUpdateBlock) -> Optional[PlaceMarkersAlignmentInfo]:
    row_alignment_infos = _get_row_alignment_infos(block)
    return None if row_alignment_infos is None else _get_block_alignment_info(block, row_alignment_infos)


def create_alignment_info(source: str, translation: str, alignment: str) -> PlaceMarkersAlignmentInfo:
    return PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize(source)],
        translation_tokens=[t for t in TOKENIZER.tokenize(translation)],
        alignment=to_word_alignment_matrix(alignment),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.STRIP,
    )


def to_word_alignment_matrix(alignment_str: str) -> WordAlignmentMatrix:
    word_pairs = AlignedWordPair.from_string(alignment_str)
    row_count = 0
    column_count = 0
    for pair in word_pairs:
        if pair.source_index + 1 > row_count:
            row_count = pair.source_index + 1
        if pair.target_index + 1 > column_count:
            column_count = pair.target_index + 1
    return WordAlignmentMatrix.from_word_pairs(row_count, column_count, word_pairs)


def update_usfm(
    rows: Sequence[UpdateUsfmRow],
    source: str,
    id_text: Optional[str] = None,
    text_behavior: UpdateUsfmTextBehavior = UpdateUsfmTextBehavior.PREFER_NEW,
    paragraph_behavior: UpdateUsfmMarkerBehavior = UpdateUsfmMarkerBehavior.PRESERVE,
    embed_behavior: UpdateUsfmMarkerBehavior = UpdateUsfmMarkerBehavior.PRESERVE,
    style_behavior: UpdateUsfmMarkerBehavior = UpdateUsfmMarkerBehavior.STRIP,
    preserve_paragraph_styles: Optional[Sequence[str]] = None,
    update_block_handlers: Optional[list[UsfmUpdateBlockHandler]] = None,
) -> Optional[str]:
    source = source.strip().replace("\r\n", "\n") + "\r\n"
    updater = UpdateUsfmParserHandler(
        rows,
        id_text,
        text_behavior,
        paragraph_behavior,
        embed_behavior,
        style_behavior,
        preserve_paragraph_styles,
        update_block_handlers,
    )
    parse_usfm(source, updater)
    return updater.get_usfm()


def assert_usfm_equals(target: Optional[str], truth: str) -> None:
    assert target is not None
    for target_line, truth_line in zip(target.split("\n"), truth.split("\n")):
        assert target_line.strip() == truth_line.strip()


def test_table_cells() -> None:
    source = (
        "One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen Fourteen Fifteen "
        "Sixteen Seventeen Eighteen Nineteen"
    )
    align_info = PlaceMarkersAlignmentInfo(
        source_tokens=[t for t in TOKENIZER.tokenize(source)],
        translation_tokens=[t for t in TOKENIZER.tokenize(source)],
        alignment=to_word_alignment_matrix(
            "0-0 1-1 2-2 3-3 4-4 5-5 6-6 7-7 8-8 9-9 10-10 11-11 12-12 13-13 14-14 15-15 16-16 17-17 18-18"
        ),
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        style_behavior=UpdateUsfmMarkerBehavior.STRIP,
    )
    rows = [UpdateUsfmRow(scr_ref("MAT 1:1"), source, metadata={"alignment_info": align_info})]
    usfm = r"""\id MAT
\c 1
\v 1 One
\tr \th1 Two \th2 Three
\tr \tc1 Four \tc2 Five
\tr \tc1 Six \tc2 Seven
\tr \tc1 Eight \tc2 Nine
\tr \tc1 Ten \tc2 Eleven
\tr \th1 Twelve \th2 Thirteen
\tr \tc1 Fourteen \tc2 Fifteen
\tr \tc1 Sixteen \tc2 Seventeen
\tr \tc1 Eighteen \tc2 Nineteen
"""

    target = update_usfm(
        rows,
        usfm,
        paragraph_behavior=UpdateUsfmMarkerBehavior.PRESERVE,
        update_block_handlers=[PlaceMarkersUsfmUpdateBlockHandler()],
    )

    assert_usfm_equals(target, usfm)
