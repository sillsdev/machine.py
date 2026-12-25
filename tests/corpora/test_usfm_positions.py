import json
from typing import List, Optional, Sequence, Tuple

import pytest
from testutils.corpora_test_helpers import TEST_DATA_PATH

from machine.corpora import UsfmParser, UsfmParserHandler, UsfmParserState, UsfmStylesheet, UsfmTokenizer, UsfmTokenType
from machine.corpora.usfm_parser_state import UsfmElementType
from machine.corpora.usfm_token import UsfmAttribute, UsfmToken

# The cases are in usfm/positions-cases.json, a file shared unchanged with machine and machine.js.
CASES = json.loads((TEST_DATA_PATH / "usfm" / "positions-cases.json").read_text(encoding="utf-8"))["cases"]
STYLESHEET = UsfmStylesheet("usfm.sty")


def _is_unclosed_milestone(token: UsfmToken, source: str) -> bool:
    # A milestone with no closing \\* is read as text that starts with its marker; a space is added after the marker
    return source.startswith("\\") and token.text is not None and token.text.startswith("\\")


def _is_legacy_figure(tokens: List[UsfmToken], token: UsfmToken, source: str) -> bool:
    # Converting a legacy figure moves the caption to the "alt" attribute and gives the text token another field
    index = next(i for i, t in enumerate(tokens) if t is token)
    return any(
        t.type is UsfmTokenType.ATTRIBUTE and t.get_attribute("alt") == source.strip()
        for t in tokens[index + 1 : index + 2]
    )


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_tokens_point_at_their_source(case: dict) -> None:
    usfm = case["usfm"]
    for preserve in (True, False):
        tokens = list(UsfmTokenizer(STYLESHEET).tokenize(usfm, preserve))
        previous_end = 0
        for token in tokens:
            assert token.offset >= previous_end
            assert token.end_offset >= token.offset
            assert token.end_offset <= len(usfm)
            source = usfm[token.offset : token.end_offset]
            if token.type is UsfmTokenType.TEXT:
                if (
                    preserve
                    and len(source) > 0
                    and not _is_unclosed_milestone(token, source)
                    and not _is_legacy_figure(tokens, token, source)
                ):
                    assert token.text == source
            elif token.type is UsfmTokenType.ATTRIBUTE:
                assert source.startswith("|")
            else:
                assert source.startswith("\\")
            previous_end = token.end_offset

        if preserve:
            # Every character of the source belongs to exactly one token
            covered = 0
            for token in tokens:
                assert token.offset == covered
                covered = token.end_offset
            assert covered == len(usfm)


def test_only_the_caption_of_a_converted_figure_differs_from_its_source() -> None:
    usfm = "\\p \\fig a|b|c|d|e|f|g|h\\fig* after"
    tokens = list(UsfmTokenizer(STYLESHEET).tokenize(usfm, True))
    excused = [
        t.text
        for t in tokens
        if t.type is UsfmTokenType.TEXT and _is_legacy_figure(tokens, t, usfm[t.offset : t.end_offset])
    ]
    assert excused == [" f"]


class _RecordingHandler(UsfmParserHandler):
    def __init__(self, usfm: str) -> None:
        self.usfm = usfm
        self.pieces: List[Tuple[str, int, int]] = []
        self.problems: List[str] = []
        self.cuts: List[int] = []
        self.outside_text_offsets: List[Tuple[int, int]] = []

    def start_para(
        self, state: UsfmParserState, marker: str, unknown: bool, attributes: Optional[Sequence[UsfmAttribute]]
    ) -> None:
        self.outside_text_offsets.append((state.text_offset, state.text_end_offset))

    def verse(
        self, state: UsfmParserState, number: str, marker: str, alt_number: Optional[str], pub_number: Optional[str]
    ) -> None:
        self.outside_text_offsets.append((state.text_offset, state.text_end_offset))

    def end_char(
        self, state: UsfmParserState, marker: str, attributes: Optional[Sequence[UsfmAttribute]], closed: bool
    ) -> None:
        self.outside_text_offsets.append((state.text_offset, state.text_end_offset))

    def got_marker(self, state: UsfmParserState, marker: str) -> None:
        # A paragraph, chapter or book marker with no note or character style open
        if state.token is not None and state.token.type in {
            UsfmTokenType.PARAGRAPH,
            UsfmTokenType.CHAPTER,
            UsfmTokenType.BOOK,
        }:
            if not any(e.type in {UsfmElementType.NOTE, UsfmElementType.CHAR} for e in state.stack):
                self.cuts.append(state.token.offset)

    def text(self, state: UsfmParserState, text: str) -> None:
        self.pieces.append((text, state.text_offset, state.text_end_offset))
        source = self.usfm[state.text_offset : state.text_end_offset] if state.text_offset >= 0 else None
        legacy_figure = state.char_tag is not None and state.char_tag.marker == "fig"
        if source is None or (source.replace("~", "\u00a0") != text and not legacy_figure):
            self.problems.append(f"text {text!r} at {state.text_offset}-{state.text_end_offset} is {source!r}")

    def opt_break(self, state: UsfmParserState) -> None:
        self.pieces.append(("//", state.text_offset, state.text_end_offset))
        if self.usfm[state.text_offset : state.text_end_offset] != "//":
            self.problems.append(f"optbreak at {state.text_offset}-{state.text_end_offset}")


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_parser_text_points_at_its_source(case: dict) -> None:
    handler = _RecordingHandler(case["usfm"])
    UsfmParser(case["usfm"], handler, STYLESHEET, tokens_preserve_whitespace=True).process_tokens()
    assert handler.problems == []


def test_text_offsets_are_reset_outside_text_and_opt_break() -> None:
    usfm = "\\p \\v 1 \\nd a//b\\nd*\\v 2"
    handler = _RecordingHandler(usfm)
    UsfmParser(usfm, handler, STYLESHEET, tokens_preserve_whitespace=True).process_tokens()
    assert handler.outside_text_offsets
    assert set(handler.outside_text_offsets) == {(-1, -1)}


def test_parser_text_with_no_break_space_and_optional_breaks() -> None:
    usfm = "\\p a~b//c"
    handler = _RecordingHandler(usfm)
    UsfmParser(usfm, handler, STYLESHEET, tokens_preserve_whitespace=True).process_tokens()
    assert handler.pieces == [(" a\u00a0b", 2, 6), ("//", 6, 8), ("c", 8, 9)]


def test_text_without_preserved_whitespace_keeps_its_source_range() -> None:
    usfm = "\\p one   two\r\n  three"
    tokens = list(UsfmTokenizer(STYLESHEET).tokenize(usfm, False))
    assert tokens[1].text == "one two three"
    assert (tokens[1].offset, tokens[1].end_offset) == (3, len(usfm))


def _to_code_points(usfm: str, utf16_index: int) -> int:
    # The shared file counts UTF-16 code units; Python counts code points
    units = 0
    for i, ch in enumerate(usfm):
        if units >= utf16_index:
            return i
        units += 2 if ord(ch) > 0xFFFF else 1
    return len(usfm)


@pytest.mark.parametrize("case", [c for c in CASES if "tokens" in c], ids=lambda c: c["id"])
def test_positions_match_the_shared_ranges(case: dict) -> None:
    usfm = case["usfm"]
    tokens = list(UsfmTokenizer(STYLESHEET).tokenize(usfm, True))
    expected_tokens = [(_to_code_points(usfm, a), _to_code_points(usfm, b)) for a, b in case["tokens"]]
    assert [(t.offset, t.end_offset) for t in tokens] == expected_tokens

    handler = _RecordingHandler(usfm)
    UsfmParser(usfm, handler, STYLESHEET, tokens_preserve_whitespace=True).process_tokens()
    expected_pieces = [(_to_code_points(usfm, a), _to_code_points(usfm, b)) for a, b in case["textPieces"]]
    assert [(p[1], p[2]) for p in handler.pieces] == expected_pieces


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_parser_cut_at_a_marker_gives_the_same_text_and_positions(case: dict) -> None:
    usfm = case["usfm"]

    def parse(text: str) -> _RecordingHandler:
        handler = _RecordingHandler(text)
        UsfmParser(text, handler, STYLESHEET, tokens_preserve_whitespace=True).process_tokens()
        return handler

    whole = parse(usfm)
    for cut in whole.cuts:
        before = parse(usfm[:cut])
        after = parse(usfm[cut:])
        # The caller adds the offset of the cut to what the parser reports for the part it was given
        joined = before.pieces + [(t, a + cut, b + cut) for t, a, b in after.pieces]
        assert joined == whole.pieces, f"cut at {cut}"


def test_unclosed_milestone_text_is_one_character_longer_than_its_range() -> None:
    usfm = "\\p a\\ts-e\r\nb"
    tokens = list(UsfmTokenizer(STYLESHEET).tokenize(usfm, True))
    text = next(
        t for t in tokens if t.type is UsfmTokenType.TEXT and t.text is not None and t.text.startswith("\\ts-e")
    )
    assert usfm[text.offset : text.end_offset] != text.text
    assert text.end_offset == len(usfm)


def test_text_before_the_attributes_of_a_milestone_leaves_the_attributes_in_no_token() -> None:
    usfm = "\\ts-s a|b\\*"
    tokens = list(UsfmTokenizer(STYLESHEET).tokenize(usfm, True))
    bar = usfm.index("|")
    assert not any(t.offset <= bar < t.end_offset for t in tokens)


def test_unclosed_milestone_with_an_optional_break_gives_every_piece_the_whole_range() -> None:
    usfm = "\\p a\\ts-e\nb//c"
    handler = _RecordingHandler(usfm)
    UsfmParser(usfm, handler, STYLESHEET, None, True).process_tokens()
    # The first piece is the text before the milestone
    pieces = handler.pieces[1:]
    assert len(pieces) > 1
    assert len({(start, end) for _, start, end in pieces}) == 1
    assert any(text == "//" for text, _, _ in pieces)


def test_opt_break_without_preserved_whitespace_and_matching_length_uses_whole_range() -> None:
    # Collapsing "  " to " " (-1) and inserting a trailing space before \p or \v (+1) leaves len(text) == source len.
    for usfm, expected in (
        ("\\p a  b//c\\p d", [("a b", 3, 10), ("//", 3, 10), ("c", 3, 10), ("d", 13, 14)]),
        ("\\p a  b//c\\v 2 d", [("a b", 3, 10), ("//", 3, 10), ("c ", 3, 10), ("d", 15, 16)]),
    ):
        tokens = list(UsfmTokenizer(STYLESHEET).tokenize(usfm, preserve_whitespace=False))
        assert tokens[1].text == "a b//c "
        assert tokens[1].end_offset - tokens[1].offset == len(tokens[1].text)
        handler = _RecordingHandler(usfm)
        UsfmParser(usfm, handler, STYLESHEET, tokens_preserve_whitespace=False).process_tokens()
        assert handler.pieces == expected


def test_legacy_figure_same_length_caption_with_opt_break_gets_whole_token_range() -> None:
    usfm = "\\p \\fig 12345|s|z|l|c|a//bc|r|\\fig*"
    handler = _RecordingHandler(usfm)
    UsfmParser(usfm, handler, STYLESHEET, tokens_preserve_whitespace=True).process_tokens()
    # The caption token spans " 12345" (7..13) and is replaced by " a//bc" (also length 6).
    assert handler.pieces[1:] == [(" a", 7, 13), ("//", 7, 13), ("bc", 7, 13)]


@pytest.mark.parametrize(
    ("replacement", "expected"),
    [
        (" x//y", [(" x", 4, 9), ("//", 4, 9), ("y", 4, 9)]),
        (" aaaa//bbbb", [(" aaaa", 4, 9), ("//", 4, 9), ("bbbb", 4, 9)]),
    ],
)
def test_edited_token_text_with_opt_break_gets_whole_token_range(
    replacement: str, expected: List[Tuple[str, int, int]]
) -> None:
    usfm = "\\v 1 a//b"
    tokens = list(UsfmTokenizer(STYLESHEET).tokenize(usfm, preserve_whitespace=True))
    text_token = next(t for t in tokens if t.type is UsfmTokenType.TEXT)
    assert text_token.is_verbatim
    text_token.text = replacement
    assert not text_token.is_verbatim
    handler = _RecordingHandler(usfm)
    UsfmParser(tokens, handler, STYLESHEET, tokens_preserve_whitespace=True).process_tokens()
    assert handler.pieces == expected


def test_unclosed_milestone_with_tab_replaced_by_space_gets_whole_token_range() -> None:
    usfm = "\\ts-e\tb//c"
    tokens = list(UsfmTokenizer(STYLESHEET).tokenize(usfm, preserve_whitespace=False))
    assert tokens[0].text == "\\ts-e b//c"
    assert len(tokens[0].text) == len(usfm)
    assert not tokens[0].is_verbatim
    handler = _RecordingHandler(usfm)
    UsfmParser(tokens, handler, STYLESHEET, tokens_preserve_whitespace=False).process_tokens()
    assert handler.pieces == [("\\ts-e b", 0, 10), ("//", 0, 10), ("c", 0, 10)]


def test_unmodified_opt_break_without_preserved_whitespace_slices_per_piece() -> None:
    usfm = "\\v 1 a//b"
    tokens = list(UsfmTokenizer(STYLESHEET).tokenize(usfm, preserve_whitespace=False))
    assert tokens[1].is_verbatim
    handler = _RecordingHandler(usfm)
    UsfmParser(tokens, handler, STYLESHEET, tokens_preserve_whitespace=False).process_tokens()
    assert handler.pieces == [("a", 5, 6), ("//", 6, 8), ("b", 8, 9)]


def test_is_verbatim_does_not_affect_equality_and_survives_same_text_assignment() -> None:
    usfm = "\\v 1 a//b"
    verbatim_token = list(UsfmTokenizer(STYLESHEET).tokenize(usfm, preserve_whitespace=True))[1]
    plain_token = UsfmToken(UsfmTokenType.TEXT, None, " a//b", None, None, 1, 5)
    assert verbatim_token.is_verbatim
    assert not plain_token.is_verbatim
    assert verbatim_token == plain_token
    verbatim_token.text = " a//b"
    assert verbatim_token.is_verbatim
    verbatim_token.text = " x//y"
    assert not verbatim_token.is_verbatim
