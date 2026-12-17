from typing import List, Optional, Tuple

import pytest

from machine.corpora import UsfmParser, UsfmParserHandler, UsfmTokenizer, UsfmTokenType


@pytest.mark.parametrize(
    ("usfm", "expected", "expected_preserve_whitespace"),
    [
        ("\\|\\*", [(UsfmTokenType.UNKNOWN, ""), (UsfmTokenType.TEXT, None), (UsfmTokenType.END, "*")], None),
        ("\\|", [(UsfmTokenType.UNKNOWN, ""), (UsfmTokenType.TEXT, None)], None),
        (
            "\\p \\| x",
            [(UsfmTokenType.PARAGRAPH, "p"), (UsfmTokenType.UNKNOWN, ""), (UsfmTokenType.TEXT, None)],
            [
                (UsfmTokenType.PARAGRAPH, "p"),
                (UsfmTokenType.TEXT, None),
                (UsfmTokenType.UNKNOWN, ""),
                (UsfmTokenType.TEXT, None),
            ],
        ),
        ("\\|\\c*", [(UsfmTokenType.UNKNOWN, ""), (UsfmTokenType.TEXT, None), (UsfmTokenType.END, "c*")], None),
        ("\\\\", [(UsfmTokenType.UNKNOWN, ""), (UsfmTokenType.UNKNOWN, "")], None),
        ("\\ ", [(UsfmTokenType.UNKNOWN, "")], [(UsfmTokenType.UNKNOWN, ""), (UsfmTokenType.TEXT, None)]),
        (" \\*", [(UsfmTokenType.TEXT, None), (UsfmTokenType.END, "*")], None),
        ("\t\\*", [(UsfmTokenType.TEXT, None), (UsfmTokenType.END, "*")], None),
        ("\n|\\*", [(UsfmTokenType.TEXT, None), (UsfmTokenType.END, "*")], None),
    ],
)
def test_half_typed_marker_does_not_throw(
    usfm: str,
    expected: List[Tuple[UsfmTokenType, Optional[str]]],
    expected_preserve_whitespace: Optional[List[Tuple[UsfmTokenType, Optional[str]]]],
) -> None:
    tokenizer = UsfmTokenizer()
    for preserve_whitespace, want in (
        (False, expected),
        (True, expected if expected_preserve_whitespace is None else expected_preserve_whitespace),
    ):
        tokens = tokenizer.tokenize(usfm, preserve_whitespace)
        assert [(token.type, token.marker) for token in tokens] == want
        assert [token.nestless_marker for token in tokens] == [marker for _, marker in want]
    UsfmParser(usfm, UsfmParserHandler()).process_tokens()
