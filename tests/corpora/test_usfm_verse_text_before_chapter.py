from typing import List, Tuple

from machine.corpora import UsfmParser, UsfmParserHandler, UsfmParserState


class _TextRecorder(UsfmParserHandler):
    def __init__(self) -> None:
        self.seen: List[Tuple[str, bool]] = []

    def text(self, state: UsfmParserState, text: str) -> None:
        self.seen.append((text.strip(), state.is_verse_text))


def _verse_text(usfm: str) -> List[Tuple[str, bool]]:
    handler = _TextRecorder()
    UsfmParser(usfm, handler).process_tokens()
    return handler.seen


def test_text_before_any_chapter_is_verse_text() -> None:
    assert _verse_text("\\p x") == [("x", True)]


def test_text_after_a_book_id_and_before_verse_1_is_not_verse_text() -> None:
    assert _verse_text("\\id GEN\\p x") == [("x", False)]
    assert _verse_text("\\id GEN\\c 1\\p x\\v 1 y") == [("x", False), ("y", True)]


def test_text_after_non_positive_or_invalid_chapter_and_before_verse_1_is_not_verse_text() -> None:
    assert _verse_text("\\c abc\\p x\\v 1 y") == [("x", False), ("y", True)]
    assert _verse_text("\\c 0\\p x\\v 1 y") == [("x", False), ("y", True)]
    assert _verse_text("\\c\\p x\\v 1 y") == [("x", False), ("y", True)]
    assert _verse_text("\\c \\p x\\v 1 y") == [("x", False), ("y", True)]
    assert _verse_text("\\id GEN\\c 1\\v 1 a\\c abc\\p x\\v 1 y") == [("a", True), ("x", False), ("y", True)]


def test_text_after_leading_invalid_verse_is_not_verse_text() -> None:
    assert _verse_text("\\v x a\\v 1 b") == [("a", False), ("b", True)]
    assert _verse_text("\\p\\v x a\\v 1 b") == [("a", False), ("b", True)]
    assert _verse_text("\\c 1\\p\\v 0 a") == [("a", True)]
