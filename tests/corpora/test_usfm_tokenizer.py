import time

from testutils.corpora_test_helpers import USFM_TEST_PROJECT_PATH

from machine.corpora import UsfmTokenizer, UsfmTokenType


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


# A token that starts at a line break gets the column of that line break here; machine and machine.js report 0.
EXPECTED_POSITIONS = [
    (1, 1),
    (1, 8),
    (2, 1),
    (2, 5),
    (3, 1),
    (3, 3),
    (4, 1),
    (4, 5),
    (5, 7),
    (5, 9),
    (5, 11),
    (5, 14),
    (7, 1),
    (7, 5),
]


def test_tokenize_line_and_column_after_newlines() -> None:
    usfm = "\\id MAT\n\\c 1\n\\p\n\\v 1 abc\n  def \\w g\\w*\n\n\\v 2 x"
    tokens = UsfmTokenizer().tokenize(usfm, preserve_whitespace=True)
    assert [(t.line_number, t.column_number) for t in tokens] == EXPECTED_POSITIONS


def test_tokenize_long_line_without_newlines_is_linear() -> None:
    tokenizer = UsfmTokenizer()
    tokenizer.tokenize(_build_single_line_usfm(50_000), preserve_whitespace=True)

    small = _build_single_line_usfm(500_000)
    large = _build_single_line_usfm(2_000_000)

    start = time.perf_counter()
    tokenizer.tokenize(small, preserve_whitespace=True)
    t_small = time.perf_counter() - start

    start = time.perf_counter()
    tokens = tokenizer.tokenize(large, preserve_whitespace=True)
    t_large = time.perf_counter() - start

    assert len(tokens) > 10000
    assert all(t.line_number == 1 for t in tokens)
    # 4x input scales ~4x when linear vs ~16x when quadratic.
    assert t_large < 8 * max(
        t_small, 0.01
    ), f"4x input took {t_large:.3f}s vs {t_small:.3f}s ({t_large / max(t_small, 0.01):.2f}x)"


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


def _read_usfm() -> str:
    with (USFM_TEST_PROJECT_PATH / "41MATTes.SFM").open("r", encoding="utf-8-sig", newline="\r\n") as file:
        return file.read()
