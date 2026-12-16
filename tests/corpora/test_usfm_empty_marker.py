import pytest

from machine.corpora import UsfmParser, UsfmParserHandler, UsfmTokenizer


@pytest.mark.parametrize("usfm", ["\\|\\*", "\\|", "\\p \\| x", "\\|\\c*", "\\\\", "\\ ", " \\*", "\t\\*", "\n|\\*"])
def test_half_typed_marker_does_not_throw(usfm: str) -> None:
    for preserve_whitespace in (False, True):
        UsfmTokenizer().tokenize(usfm, preserve_whitespace)
    UsfmParser(usfm, UsfmParserHandler()).process_tokens()
