from io import BytesIO, StringIO

from pytest import raises
from testutils.corpora_test_helpers import CUSTOM_VERS_PATH

from machine.scripture import (
    ENGLISH_VERSIFICATION,
    ORIGINAL_VERSIFICATION,
    RUSSIAN_ORTHODOX_VERSIFICATION,
    RUSSIAN_PROTESTANT_VERSIFICATION,
    SEPTUAGINT_VERSIFICATION,
    VULGATE_VERSIFICATION,
    VerseRef,
    Versification,
    VersificationType,
)


def test_parse_valid() -> None:
    src = (
        '# Versification  "Test"\n'
        "# Version=1.9\n"
        "GEN 1:31 2:25 3:24 4:26 5:32 6:22 7:24 8:22 9:29 10:32 11:32 12:20 13:18 14:24 15:21 16:16 17:27 18:33 19:38 "
        "20:18 21:34 22:24 23:20 24:67\n"
        "MRK 1:45 2:28 3:35 4:41 5:44 6:56\n"
        "MRK 5:44 = MRK 6:1\n"
    )
    stream = StringIO(src)
    versification = Versification.parse(stream, "vers.txt")
    assert versification.get_last_book() == 41
    assert versification.get_last_chapter(1) == 24
    assert versification.get_last_chapter(41) == 6
    assert versification.get_last_verse(41, 2) == 28

    reference = VerseRef.from_bbbcccvvv(41005044, versification)
    reference.change_versification(ORIGINAL_VERSIFICATION)
    assert reference.bbbcccvvv == 41006001


def test_parse_without_name() -> None:
    src = "GEN 1:31\n" "MRK 1:45\n"
    stream = StringIO(src)
    with raises(RuntimeError):
        Versification.parse(stream, "vers.txt")


def test_parse_invalid_syntax() -> None:
    src = "GEN 1:31 MRK 1:-8MAT 5:44 = FFF6,1\n"
    stream = StringIO(src)
    with raises(RuntimeError):
        Versification.parse(stream, "vers.txt", fallback_name="name")


def test_custom_versification() -> None:
    src = (
        '# Versification  "Test"\n'
        "# Version=1.9\n"
        "GEN 1:31 2:25 3:24 4:26 5:32 6:22 7:24 8:22 9:29 10:32 11:32 12:20 13:18 14:24 15:21 16:16 17:27 18:33 19:38 "
        "20:18 21:34 22:24 23:20 24:67\n"
        "MRK 1:45 2:28 3:35 4:41 5:44 6:56\n"
        "MRK 5:44 = MRK 6:1\n"
    )
    stream = StringIO(src)
    versification = Versification("custom", "vers.txt", ENGLISH_VERSIFICATION)
    versification = Versification.parse(stream, "vers.txt", versification, "custom")
    assert versification.get_last_book() == 123
    assert versification.get_last_chapter(1) == 50
    assert versification.get_last_chapter(41) == 16
    assert versification.get_last_verse(41, 2) == 28

    reference = VerseRef.from_bbbcccvvv(41005044, versification)
    reference.change_versification(ORIGINAL_VERSIFICATION)
    assert reference.bbbcccvvv == 41006001


def test_utf_16_encoding_filename() -> None:
    versification = Versification.load(CUSTOM_VERS_PATH, ENGLISH_VERSIFICATION, "custom")
    assert versification.get_last_verse(47, 13) == 13


def test_utf_16_encoding_stream() -> None:
    with open(CUSTOM_VERS_PATH, "rb") as stream:
        versification = Versification.load(stream, ENGLISH_VERSIFICATION, "custom")
        assert versification.get_last_verse(47, 13) == 13

    with open(CUSTOM_VERS_PATH, "rb") as stream:
        stream = BytesIO(stream.read())
        versification = Versification.load(stream, ENGLISH_VERSIFICATION, "custom")
        assert versification.get_last_verse(47, 13) == 13


def test_load_custom_versification_stream_uses_last_duplicate_segment() -> None:
    stream = BytesIO(b"*ESG 4:8,-,a\n*ESG 4:8,-,b\n")
    versification = Versification.load(stream, ENGLISH_VERSIFICATION, "custom", filename="custom.vrs")

    reference = VerseRef("ESG", "4", "8", versification)
    assert versification.verse_segments[reference.bbbcccvvv] == {"", "b"}


def test_parse_custom_versification_with_filename_uses_last_duplicate_segment() -> None:
    src = "*ESG 4:8,-,a\n*ESG 4:8,-,b\n"
    versification = Versification.parse(StringIO(src), "custom.vrs", Versification("English"))

    reference = VerseRef("ESG", "4", "8", versification)
    assert versification.verse_segments[reference.bbbcccvvv] == {"", "b"}


def test_parse_builtin_versification_rejects_duplicate_segments() -> None:
    src = "*ESG 4:8,-,a\n*ESG 4:8,-,b\n"

    with raises(RuntimeError, match="duplicate segment"):
        Versification.parse(StringIO(src), versification=Versification("English"))


def test_builtin_versification_type() -> None:
    assert ENGLISH_VERSIFICATION.type == VersificationType.ENGLISH
    assert ORIGINAL_VERSIFICATION.type == VersificationType.ORIGINAL
    assert RUSSIAN_ORTHODOX_VERSIFICATION.type == VersificationType.RUSSIAN_ORTHODOX
    assert RUSSIAN_PROTESTANT_VERSIFICATION.type == VersificationType.RUSSIAN_PROTESTANT
    assert VULGATE_VERSIFICATION.type == VersificationType.VULGATE
    assert SEPTUAGINT_VERSIFICATION.type == VersificationType.SEPTUAGINT


def test_all_included_verses() -> None:
    original_verses = list(ORIGINAL_VERSIFICATION.all_included_verses())
    assert len(original_verses) == 41899
    assert original_verses[21899].bbbcccvvv == 27003024
    english_verses = list(ENGLISH_VERSIFICATION.all_included_verses())
    assert len(english_verses) == 38393
    assert english_verses[-1].bbbcccvvv == 123001020
    russian_orthodox_verses = list(RUSSIAN_ORTHODOX_VERSIFICATION.all_included_verses())
    assert len(russian_orthodox_verses) == 37280
    assert russian_orthodox_verses[-1].bbbcccvvv == 83001015

    original_verses_genesis = list(ORIGINAL_VERSIFICATION.all_included_verses({1: None}))
    assert len(original_verses_genesis) == 1533

    original_verses_genesis_chapter_one = list(ORIGINAL_VERSIFICATION.all_included_verses({1: {1}}))
    assert len(original_verses_genesis_chapter_one) == 31


def test_has_cross_book_mappings() -> None:
    assert not ORIGINAL_VERSIFICATION.has_cross_book_mappings()
    assert ENGLISH_VERSIFICATION.has_cross_book_mappings()
    assert RUSSIAN_ORTHODOX_VERSIFICATION.has_cross_book_mappings()
    assert not RUSSIAN_PROTESTANT_VERSIFICATION.has_cross_book_mappings()
    assert VULGATE_VERSIFICATION.has_cross_book_mappings()
    assert VULGATE_VERSIFICATION.has_cross_book_mappings(ENGLISH_VERSIFICATION)


def test_is_equivalent_to() -> None:
    def create_custom_versification(src: str, name: str) -> Versification:
        versification = Versification(name, "vers.txt", ENGLISH_VERSIFICATION)
        return Versification.parse(StringIO(src), "vers.txt", versification, name)

    custom_vrs1 = create_custom_versification("MAT 1:2 = MAT 1:1\nMAT 1:1 = MAT 1:2\n-EXO 25:6\n-EXO 28:23", "custom1")
    custom_vrs2 = create_custom_versification("MAT 1:1 = MAT 1:2\nMAT 1:2 = MAT 1:1\n-EXO 28:23\n-EXO 25:6", "custom2")
    custom_vrs3 = create_custom_versification(
        "MAT 1:1 = MAT 1:2\n# This is a comment\nMAT 1:2 = MAT 1:1\nMAT 1:2 = MAT 1:1\n-EXO 25:6\n-EXO 28:23",
        "custom3",
    )
    custom_vrs4 = create_custom_versification(
        "&MAT 1:2-3 = MAT 1:2\nMAT 1:4 = MAT 1:3\n-EXO 25:6\n-EXO 28:23", "custom4"
    )
    custom_vrs5 = create_custom_versification("", "custom5")

    assert ENGLISH_VERSIFICATION.is_equivalent_to(ENGLISH_VERSIFICATION)
    assert not ENGLISH_VERSIFICATION.is_equivalent_to(ORIGINAL_VERSIFICATION)
    assert ORIGINAL_VERSIFICATION.is_equivalent_to(ORIGINAL_VERSIFICATION)
    assert not ORIGINAL_VERSIFICATION.is_equivalent_to(ENGLISH_VERSIFICATION)
    assert custom_vrs1.is_equivalent_to(custom_vrs1)
    assert custom_vrs1.is_equivalent_to(custom_vrs2)
    assert custom_vrs1.is_equivalent_to(custom_vrs3)
    assert not custom_vrs1.is_equivalent_to(custom_vrs4)
    assert not custom_vrs1.is_equivalent_to(custom_vrs5)
    assert custom_vrs5.is_equivalent_to(ENGLISH_VERSIFICATION)
