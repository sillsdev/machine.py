import gc
import time
from typing import Sequence

from testutils.corpora_test_helpers import USFM_TEST_PROJECT_PATH

from machine.corpora import UsfmStylesheet, UsfmToken, UsfmTokenizer, UsfmTokenType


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
    tokenizer = UsfmTokenizer()
    tokenizer.tokenize(_build_single_line_usfm(50_000), preserve_whitespace=True)

    small = _build_single_line_usfm(250_000)
    large = _build_single_line_usfm(2_000_000)

    t_small, _ = _min_tokenize_time(tokenizer, small)
    t_large, tokens = _min_tokenize_time(tokenizer, large)

    assert len(tokens) > 10000
    assert all(t.line_number == 1 for t in tokens)
    # 8x input scales ~8x when linear vs ~22x under coverage when quadratic.
    baseline = max(t_small, 0.01)
    assert t_large < 14 * baseline, f"8x input took {t_large:.3f}s vs {t_small:.3f}s ({t_large / baseline:.2f}x)"


def _min_tokenize_time(tokenizer: UsfmTokenizer, usfm: str, runs: int = 3) -> tuple[float, Sequence[UsfmToken]]:
    best = float("inf")
    tokens: Sequence[UsfmToken] = ()
    for _ in range(runs):
        tokens = ()
        gc.collect()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            start = time.perf_counter()
            tokens = tokenizer.tokenize(usfm, preserve_whitespace=True)
            elapsed = time.perf_counter() - start
        finally:
            if gc_was_enabled:
                gc.enable()
        if elapsed < best:
            best = elapsed
    return best, tokens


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


def _read_usfm() -> str:
    with (USFM_TEST_PROJECT_PATH / "41MATTes.SFM").open("r", encoding="utf-8-sig", newline="\r\n") as file:
        return file.read()
