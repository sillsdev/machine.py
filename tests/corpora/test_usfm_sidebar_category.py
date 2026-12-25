from typing import List, Optional

import pytest

from machine.corpora import UsfmParser, UsfmParserHandler, UsfmParserState


class _SidebarRecorder(UsfmParserHandler):
    def __init__(self) -> None:
        self.categories: List[Optional[str]] = []
        self.texts: List[str] = []

    def start_sidebar(self, state: UsfmParserState, marker: str, category: Optional[str]) -> None:
        self.categories.append(category)

    def text(self, state: UsfmParserState, text: str) -> None:
        self.texts.append(text)


def test_sidebar_category_is_read_from_cat() -> None:
    handler = _SidebarRecorder()
    UsfmParser("\\esb \\cat sb\\cat*\\p text\\esbe", handler).process_tokens()
    assert handler.categories == ["sb"]
    assert all("sb" not in t for t in handler.texts)
    assert [t for t in handler.texts if t != ""] == ["text"]


def test_sidebar_category_at_eof_is_consumed() -> None:
    handler = _SidebarRecorder()
    UsfmParser("\\esb \\cat sb\\cat*", handler).process_tokens()
    assert handler.categories == ["sb"]
    assert handler.texts == []


@pytest.mark.parametrize(
    ("usfm", "expected_texts"),
    [
        ("\\esb \\p text\\esbe", ["text"]),
        ("\\esb \\cat \\cat*\\p text\\esbe", ["text"]),
        ("\\esb \\cat sb\\p text\\esbe", ["sb", "text"]),
        ("\\esb", []),
        ("\\esb \\cat", []),
        ("\\esb \\cat sb", ["sb"]),
        ("\\esb \\cat \\cat*", []),
    ],
)
def test_sidebar_category_missing_or_malformed_is_none(usfm: str, expected_texts: List[str]) -> None:
    handler = _SidebarRecorder()
    UsfmParser(usfm, handler).process_tokens()
    assert handler.categories == [None]
    assert [t for t in handler.texts if t != ""] == expected_texts
