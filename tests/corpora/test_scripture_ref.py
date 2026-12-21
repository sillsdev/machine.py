from io import StringIO

from pytest import raises

from machine.corpora import ScriptureRef
from machine.scripture import ENGLISH_VERSIFICATION, ORIGINAL_VERSIFICATION, Versification


def test_compare_to():
    assert compare_to("MAT 1:1", "MAT 1:2") == -1, "VerseLessThan"
    assert compare_to("MAT 1:1", "MAT 1:1") == 0, "VerseEqualTo"
    assert compare_to("MAT 1:2", "MAT 1:1") == 1, "VerseGreaterThan"
    assert compare_to("MAT 1:1-3", "MAT 1:1") == 1, "MultiVerseExtensionGreaterThan"
    assert compare_to("MAT 1:1", "MAT 1:1-3") == -1, "MultiVerseExtensionLessThan"
    assert compare_to("MAT 1:1-3", "MAT 1:2") == -1, "MultiVerseStartLessThan"
    assert compare_to("MAT 1:2", "MAT 1:1-3") == 1, "MultiVerseEndGreaterThan"
    assert compare_to("MAT 1:0/1:p", "MAT 1:0/2:p") == -1, "NonVerseLessThan"
    assert compare_to("MAT 1:0/1:p", "MAT 1:0/1:p") == 0, "NonVerseEqualTo"
    assert compare_to("MAT 1:0/2:p", "MAT 1:0/1:p") == 1, "NonVerseGreaterThan"
    assert compare_to("MAT 1:0/1:esb", "MAT 1:0/1:esb/1:p") == -1, "NonVerseParentChild"
    assert compare_to("MAT 1:0/2:esb", "MAT 1:0/1:esb/1:p") == 1, "NonVerseParentOtherChild"
    assert compare_to("MAT 1:0/p", "MAT 1:0/2:p") == 0, "RelaxedSameMarker"
    assert compare_to("MAT 1:0/p", "MAT 1:0/2:esb") == 1, "RelaxedSameLevel"
    assert compare_to("MAT 1:0/esb", "MAT 1:0/1:esb/1:p") == -1, "RelaxedParentChild"
    assert compare_to("MAT 1:0/2:esb", "MAT 1:0/esb/p") == -1, "ParentRelaxedChild"


def test_compare_to_double_mapping_is_antisymmetric() -> None:
    # Custom 14:8 holds Original 14:8-9; custom 14:9 and 14:10 together hold Original 14:10.
    custom = Versification.parse(
        StringIO("GEN 14:8 = GEN 14:9\nGEN 14:8 = GEN 14:8\nGEN 14:9 = GEN 14:10\nGEN 14:10 = GEN 14:10\n"),
        "custom.vrs",
        Versification("custom", "custom.vrs", ORIGINAL_VERSIFICATION),
        "custom",
    )
    # English 1CH 12:4 holds Original 12:4-5.
    expected_signs = [
        (custom, "GEN 14:8", "GEN 14:9", -1),
        (custom, "GEN 14:9", "GEN 14:9", 1),
        (custom, "GEN 14:9", "GEN 14:10", 0),
        (custom, "GEN 14:10", "GEN 14:10", 0),
        (custom, "GEN 14:11", "GEN 14:10", 1),
        (ENGLISH_VERSIFICATION, "1CH 12:4", "1CH 12:4", 1),
        (ENGLISH_VERSIFICATION, "1CH 12:4", "1CH 12:5", 0),
        (ENGLISH_VERSIFICATION, "1CH 12:5", "1CH 12:5", 1),
    ]
    for versification, ref_str, original_str, expected in expected_signs:
        ref = ScriptureRef.parse(ref_str, versification)
        original = ScriptureRef.parse(original_str, ORIGINAL_VERSIFICATION)
        for compare_segments in (True, False):
            case = f"{versification.name} {ref_str} vs Original {original_str}, compare_segments={compare_segments}"
            assert sign(ref.compare_to(original, compare_segments)) == expected, case
            assert sign(original.compare_to(ref, compare_segments)) == -expected, case


def test_is_equal_to():
    ref1 = ScriptureRef.parse("MAT 1:1/1:p")
    ref1dup = ScriptureRef.parse("MAT 1:1/1:p")
    ref2 = ScriptureRef.parse("MAT 1:2/1:p")
    obj1 = "A different type"

    assert ref1 == ref1dup
    assert ref1 != ref2
    assert ref1 != obj1


def test_is_equal_to_throws_argument_exception():
    ref1 = ScriptureRef.parse("MAT 1:1/1:p")
    obj1 = "A different type"

    with raises(TypeError):
        ref1.compare_to(obj1)


def compare_to(ref1_str, ref2_str):
    ref1 = ScriptureRef.parse(ref1_str)
    ref2 = ScriptureRef.parse(ref2_str)

    return ref1.compare_to(ref2)


def sign(x: int) -> int:
    return (x > 0) - (x < 0)
