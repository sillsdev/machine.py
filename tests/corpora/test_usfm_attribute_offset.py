from machine.corpora import UsfmStylesheet, UsfmTokenizer, UsfmTokenType


def test_attribute_offset_is_the_position_of_the_value_in_the_attribute_text() -> None:
    usfm = '\\p \\w word|lemma="x" strong="H1"\\w*'
    tokens = UsfmTokenizer(UsfmStylesheet("usfm.sty")).tokenize(usfm)
    attributes = next(t for t in tokens if t.type is UsfmTokenType.ATTRIBUTE).attributes
    assert attributes is not None
    assert [(a.name, a.value, a.offset) for a in attributes] == [("lemma", "x", 7), ("strong", "H1", 18)]
