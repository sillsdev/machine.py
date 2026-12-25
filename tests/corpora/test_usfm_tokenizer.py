from typing import Optional

from testutils.corpora_test_helpers import USFM_TEST_PROJECT_PATH

from machine.corpora import UsfmStylesheet, UsfmTokenizer, UsfmTokenType


def test_tokenize() -> None:
    usfm = _read_usfm()
    usfm_tokenizer = UsfmTokenizer()
    tokens = usfm_tokenizer.tokenize(usfm)
    assert len(tokens) == 230

    assert tokens[0].type is UsfmTokenType.BOOK
    assert tokens[0].marker == "id"
    assert tokens[0].data == "MAT"
    assert tokens[0].line_number == 1
    assert tokens[0].column_number == 1

    assert tokens[31].type is UsfmTokenType.TEXT
    assert tokens[31].text == "Chapter One "
    assert tokens[31].line_number == 9
    assert tokens[31].column_number == 4

    assert tokens[32].type is UsfmTokenType.VERSE
    assert tokens[32].marker == "v"
    assert tokens[32].data == "1"
    assert tokens[32].line_number == 10
    assert tokens[32].column_number == 1

    assert tokens[41].type is UsfmTokenType.NOTE
    assert tokens[41].marker == "f"
    assert tokens[41].data == "+"
    assert tokens[41].line_number == 10
    assert tokens[41].column_number == 52


def test_detokenize() -> None:
    usfm = _read_usfm()
    usfm_tokenizer = UsfmTokenizer()
    tokens = usfm_tokenizer.tokenize(usfm)
    result = usfm_tokenizer.detokenize(tokens)
    assert result == usfm


def test_tokenize_ending_paragraph_marker() -> None:
    usfm = r"""\id MAT - Test
\c 1
\v 1 Descriptive title\x - \xo 18:16 \xt  hello world\x*\p
"""
    tokens = UsfmTokenizer().tokenize(usfm)
    assert len(tokens) == 13


# A token that starts at a line break is in column 0, as in the C# and TypeScript readers.
EXPECTED_POSITIONS = [
    (1, 1),
    (1, 0),
    (2, 1),
    (2, 0),
    (3, 1),
    (3, 0),
    (4, 1),
    (4, 5),
    (5, 7),
    (5, 9),
    (5, 11),
    (5, 0),
    (7, 1),
    (7, 5),
]


def test_tokenize_line_and_column_after_newlines() -> None:
    usfm = "\\id MAT\n\\c 1\n\\p\n\\v 1 abc\n  def \\w g\\w*\n\n\\v 2 x"
    tokens = UsfmTokenizer().tokenize(usfm, preserve_whitespace=True)
    assert [(t.line_number, t.column_number) for t in tokens] == EXPECTED_POSITIONS


def test_tokenize_long_line_without_newlines_is_linear() -> None:
    usfm = _ScanCountingStr(_build_single_line_usfm(50_000))

    tokens = UsfmTokenizer().tokenize(usfm, preserve_whitespace=True)

    assert len(tokens) > 1000
    assert all(t.line_number == 1 for t in tokens)
    # A rescan from the start on every token would be hundreds of times the length
    assert 0 < usfm.scanned <= 3 * len(usfm)


class _ScanCountingStr(str):
    """Counts the characters that line-break searches and slices read, which does not depend on timing."""

    scanned = 0

    def count(self, sub: str, start: int = 0, end: Optional[int] = None) -> int:  # type: ignore[override]
        start, end, _ = slice(start, end).indices(len(self))
        if sub == "\n":
            self.scanned += max(end - start, 0)
        return super().count(sub, start, end)

    def rfind(self, sub: str, start: int = 0, end: Optional[int] = None) -> int:  # type: ignore[override]
        start, end, _ = slice(start, end).indices(len(self))
        found = super().rfind(sub, start, end)
        if sub == "\n":
            self.scanned += max(end - max(found, start), 0)
        return found

    def __getitem__(self, key):  # type: ignore[override]
        if isinstance(key, slice):
            self.scanned += len(range(*key.indices(len(self))))
        return super().__getitem__(key)


def _build_single_line_usfm(min_length: int) -> str:
    parts = ["\\id GEN \\c 1 \\p "]
    length = 0
    v = 1
    while length < min_length:
        part = f"\\v {v} In the beginning God created \\w word\\w* the earth "
        parts.append(part)
        length += len(part)
        v += 1
    return "".join(parts)


def test_attribute_offset_is_the_position_of_the_value_in_the_attribute_text() -> None:
    usfm = '\\p \\w word|lemma="x" strong="H1"\\w*'
    tokens = UsfmTokenizer(UsfmStylesheet("usfm.sty")).tokenize(usfm)
    attributes = next(t for t in tokens if t.type is UsfmTokenType.ATTRIBUTE).attributes
    assert attributes is not None
    assert [(a.name, a.value, a.offset) for a in attributes] == [("lemma", "x", 7), ("strong", "H1", 18)]


def test_tokenize_unclosed_milestone_trailing_backslash() -> None:
    for preserve in (True, False):
        tokens = UsfmTokenizer().tokenize("\\ts-s\\", preserve_whitespace=preserve)
        assert [(t.type, t.marker, t.text, t.offset, t.end_offset) for t in tokens] == [
            (UsfmTokenType.TEXT, None, "\\ts-s", 0, 5),
            (UsfmTokenType.UNKNOWN, "", None, 5, 6),
        ]


def test_tokenize_unclosed_milestone_keeps_the_next_marker() -> None:
    for usfm in ("\\p a \\ts-s\\f + \\ft note\\f* b", "\\p a \\ts-s\\v 2 b"):
        tokens = UsfmTokenizer().tokenize(usfm)
        assert any(t.type is UsfmTokenType.TEXT and t.text is not None and t.text.rstrip() == "\\ts-s" for t in tokens)
        assert any(t.type in {UsfmTokenType.NOTE, UsfmTokenType.VERSE} for t in tokens)
        assert not any(t.text is not None and ("\\f" in t.text or "\\v" in t.text) for t in tokens)


def _read_usfm() -> str:
    with (USFM_TEST_PROJECT_PATH / "41MATTes.SFM").open("r", encoding="utf-8-sig", newline="\r\n") as file:
        return file.read()
