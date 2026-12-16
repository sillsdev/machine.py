from typing import List, Optional

from machine.corpora import UsfmParser, UsfmParserHandler, UsfmParserState


class _SidebarRecorder(UsfmParserHandler):
    def __init__(self) -> None:
        self.categories: List[Optional[str]] = []

    def start_sidebar(self, state: UsfmParserState, marker: str, category: Optional[str]) -> None:
        self.categories.append(category)


def test_sidebar_category_is_read_from_cat() -> None:
    handler = _SidebarRecorder()
    UsfmParser("\\esb \\cat sb\\cat*\\p text\\esbe", handler).process_tokens()
    assert handler.categories == ["sb"]
