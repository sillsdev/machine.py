"""Runs the official USFM test cases (https://github.com/usfm-bible/tcdocs, folder "tests") through the parser and
compares each result with the committed baseline. Skipped unless USFM_TCDOCS_DIR names a local copy of tcdocs.

The baseline belongs to tcdocs commit 48a991e (main, a 3.2 draft): git clone https://github.com/usfm-bible/tcdocs,
git -C tcdocs checkout 48a991e, then set USFM_TCDOCS_DIR to the clone. Another commit may report differences.
To update the baseline, run the test with the variable set. Copy each tab-separated line it prints under "regression"
or "changed" into baseline.tsv (replacing the case's old line) without the indentation the test runner adds, write the
reason in place of TODO, and delete the lines of the cases it reports as "unexpected improvement"."""

import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.etree import ElementTree

import pytest
from testutils.corpora_test_helpers import TEST_DATA_PATH

from machine.corpora import UsfmAttribute, UsfmParser, UsfmParserHandler, UsfmParserState, UsfmStylesheet

ENVIRONMENT_VARIABLE = "USFM_TCDOCS_DIR"
BASELINE_PATH = TEST_DATA_PATH / "usfm-conformance" / "baseline.tsv"

WHITE_SPACE = re.compile("[\\s\u00a0\u200b-\u200f\u2028\u2029\ufeff]+")
MARKER = re.compile(r"\\\+?[A-Za-z0-9\-]+\*?")
ATTRIBUTES = re.compile(r"\|[^\\]*")
LETTER = re.compile(r"[^\W\d_]")
# USX elements that start a word, as the parser's start events for them do. A verse starts one too, which
# matters when a source repeats a verse number and the two texts are joined.
BLOCK_ELEMENTS = frozenset(("para", "row", "cell"))

Note = Tuple[Optional[str], Optional[str], Optional[str], str]


def normalize(text: str) -> str:
    return WHITE_SPACE.sub(" ", text).strip()


class Reduced:
    def __init__(self) -> None:
        self.book: Optional[str] = None
        self.sequence: List[Tuple[str, str]] = []
        self.text: Dict[Tuple[str, str], str] = defaultdict(str)
        self.notes: List[List[Optional[str]]] = []

    def non_empty_text(self) -> Dict[Tuple[str, str], str]:
        """The text of each verse with white space normalized, without the empty verses."""
        return {k: n for k, v in self.text.items() if (n := normalize(v))}


class RecordingHandler(UsfmParserHandler):
    def __init__(self) -> None:
        self.result = Reduced()
        self.letters: Counter[str] = Counter()
        self._chapter = "0"
        self._verse = "0"
        self._note: Optional[List[Optional[str]]] = None

    def _record_letters(self, *values: Optional[str]) -> None:
        for value in values:
            if value:
                self.letters.update(LETTER.findall(value.lower()))

    def start_book(self, state: UsfmParserState, marker: str, code: str) -> None:
        self.result.book = code
        self._record_letters(code)

    def chapter(
        self,
        state: UsfmParserState,
        number: str,
        marker: str,
        alt_number: Optional[str],
        pub_number: Optional[str],
    ) -> None:
        self._chapter, self._verse = number, "0"
        self.result.sequence.append(("c", number))
        self._record_letters(number, alt_number, pub_number)

    def verse(
        self,
        state: UsfmParserState,
        number: str,
        marker: str,
        alt_number: Optional[str],
        pub_number: Optional[str],
    ) -> None:
        self._verse = number
        self.result.sequence.append(("v", number))
        self._record_letters(number, alt_number, pub_number)
        self._break_word()

    def start_note(self, state: UsfmParserState, marker: str, caller: str, category: Optional[str]) -> None:
        self._note = [marker, caller, category, ""]
        self.result.notes.append(self._note)
        self._record_letters(caller, category)

    def end_note(self, state: UsfmParserState, marker: str, closed: bool) -> None:
        self._note = None

    def start_para(
        self,
        state: UsfmParserState,
        marker: str,
        unknown: bool,
        attributes: Optional[Sequence[UsfmAttribute]],
    ) -> None:
        self._break_word()

    def start_row(self, state: UsfmParserState, marker: str) -> None:
        self._break_word()

    def start_cell(self, state: UsfmParserState, marker: str, align: str, colspan: int) -> None:
        self._break_word()

    def _break_word(self) -> None:
        if self._note is None:
            self.result.text[(self._chapter, self._verse)] += " "

    def start_sidebar(self, state: UsfmParserState, marker: str, category: Optional[str]) -> None:
        self._record_letters(category)

    def ref(self, state: UsfmParserState, marker: str, display: str, target: str) -> None:
        self.text(state, display)

    def text(self, state: UsfmParserState, text: str) -> None:
        self._record_letters(text)
        if self._note is not None:
            self._note[3] = (self._note[3] or "") + text
        else:
            self.result.text[(self._chapter, self._verse)] += text


def read_expected(xml_file: Path) -> Reduced:
    reduced = Reduced()
    state = {"c": "0", "v": "0"}

    def walk(element: ElementTree.Element) -> None:
        tag = element.tag
        number = element.get("number")
        if tag == "book":
            reduced.book = element.get("code")
        if tag == "chapter" and number:
            state["c"], state["v"] = number, "0"
            reduced.sequence.append(("c", number))
        if tag == "verse" and number:
            state["v"] = number
            reduced.sequence.append(("v", number))
            reduced.text[(state["c"], state["v"])] += " "
        if tag == "note":
            reduced.notes.append(
                [
                    element.get("style"),
                    element.get("caller"),
                    element.get("category"),
                    "".join(element.itertext()),
                ]
            )
            return
        if tag in BLOCK_ELEMENTS:
            reduced.text[(state["c"], state["v"])] += " "
        if element.text and tag != "usx":
            reduced.text[(state["c"], state["v"])] += element.text
        for child in element:
            walk(child)
            if child.tail:
                reduced.text[(state["c"], state["v"])] += child.tail

    walk(ElementTree.parse(xml_file).getroot())
    return reduced


def compare(expected: Reduced, actual: Reduced) -> Optional[str]:
    differences: List[str] = []
    if expected.book != actual.book:
        differences.append("book code")
    if expected.sequence != actual.sequence:
        differences.append("chapter/verse sequence")
    if [n[:2] for n in expected.notes] != [n[:2] for n in actual.notes]:
        if len(expected.notes) != len(actual.notes) or [n[0] for n in expected.notes] != [n[0] for n in actual.notes]:
            differences.append("note count/style/caller")
        else:
            differences.append("note caller")
    if len(expected.notes) == len(actual.notes):
        if [n[2] or None for n in expected.notes] != [n[2] or None for n in actual.notes]:
            differences.append("note category")
        if [normalize(n[3] or "") for n in expected.notes] != [normalize(n[3] or "") for n in actual.notes]:
            differences.append("note text")
    if expected.non_empty_text() != actual.non_empty_text():
        differences.append("verse text")
    return f"differs: {'; '.join(differences)}" if differences else None


def lost_letters(usfm: str, handler: RecordingHandler) -> bool:
    # Strip attribute spans before markers so multiline attributes end at the closing backslash.
    source = MARKER.sub(" ", ATTRIBUTES.sub(" ", usfm)).lower()
    return bool(Counter(LETTER.findall(source)) - handler.letters)


def evaluate(directory: Path, usfm_file: Path, metadata: str) -> Optional[str]:
    match = re.search(r"<validated>(.*?)</validated>", metadata, re.S)
    if match is None:
        return "invalid metadata: missing <validated>"
    status = match.group(1).strip()
    if status not in ("pass", "fail"):
        return f"invalid metadata: unexpected <validated> '{status}'"
    should_pass = status == "pass"
    usfm = usfm_file.read_bytes().decode("utf-8", errors="replace").lstrip("\ufeff")
    handler = RecordingHandler()
    try:
        UsfmParser(usfm, handler, UsfmStylesheet("usfm.sty"), None, False).process_tokens()
    except Exception:
        return "throws"
    if not should_pass:
        return "text lost" if lost_letters(usfm, handler) else None
    xml_file = directory / "origin.xml"
    if not xml_file.exists():
        return "missing origin.xml"
    return compare(read_expected(xml_file), handler.result)


def read_baseline(path: Path = BASELINE_PATH) -> Dict[str, str]:
    baseline: Dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3 or not parts[0] or not parts[1]:
            raise ValueError(f"{path}:{line_number}: expected 'case<TAB>result<TAB>reason'")
        case_id, result, _ = parts
        if case_id in baseline:
            raise ValueError(f"{path}:{line_number}: duplicate case id '{case_id}'")
        baseline[case_id] = result
    return baseline


def test_official_cases_match_baseline() -> None:
    root = os.environ.get(ENVIRONMENT_VARIABLE)
    if not root:
        pytest.skip(f"Set {ENVIRONMENT_VARIABLE} to a local copy of usfm-bible/tcdocs to run the official cases.")
    tests_dir = Path(root) / "tests"
    assert tests_dir.is_dir(), f"{tests_dir} does not exist"

    actual: Dict[str, str] = {}
    cases = 0
    for metadata_file in sorted(tests_dir.rglob("metadata.xml")):
        directory = metadata_file.parent
        usfm_file = next((directory / n for n in ("origin.usfm", "origin.sfm") if (directory / n).exists()), None)
        if usfm_file is None:
            continue
        cases += 1
        case_id = directory.relative_to(tests_dir).as_posix()
        result = evaluate(directory, usfm_file, metadata_file.read_text(encoding="utf-8"))
        if result is not None:
            actual[case_id] = result
    assert cases > 0, "no test cases found"

    problems = report_problems(actual, read_baseline())
    if problems:
        pytest.fail("\n".join(problems), pytrace=False)


def report_problems(actual: Dict[str, str], expected: Dict[str, str]) -> List[str]:
    problems: List[str] = []
    for case_id, result in sorted(actual.items()):
        if case_id not in expected:
            problems.append(f"# regression (baseline: matches)\n{case_id}\t{result}\tTODO")
        elif expected[case_id] != result:
            problems.append(f"# changed (baseline: '{expected[case_id]}')\n{case_id}\t{result}\tTODO")
    for case_id in sorted(set(expected) - set(actual)):
        problems.append(f"# unexpected improvement or missing case: {case_id} (baseline: '{expected[case_id]}')")
    return problems


def test_lost_letters_records_callback_arguments() -> None:
    usfm = (
        "\\id GEN\n"
        "\\c 1a \\ca 2a\\ca* \\cp First\n"
        "\\p\n"
        "\\v 3b \\va 4b\\va*\\vp Three\\vp* Hello\\f + \\cat People\\cat* \\ft See \\ref Micah 5:2|MIC 5:2\\ref*\\f*\n"
        "\\esb \\esbc Background\\esbc*\n"
        "\\p Sidebar\n"
        "\\esbe\n"
    )
    handler = RecordingHandler()
    UsfmParser(usfm, handler, UsfmStylesheet("usfm.sty"), None, False).process_tokens()
    assert not lost_letters(usfm, handler)
    assert lost_letters(usfm + "Z", handler)
    assert handler.result.non_empty_text()[("1a", "3b")] == "Hello Sidebar"
    assert [n[:3] + [normalize(n[3] or "")] for n in handler.result.notes] == [["f", "+", "People", "See Micah 5:2"]]


def test_compare_reports_all_differences() -> None:
    expected = Reduced()
    expected.book = "GEN"
    expected.notes = [["f", "+", "People", "Alpha"]]
    expected.text[("1", "1")] = "One"

    actual = Reduced()
    actual.book = "EXO"
    actual.notes = [["f", "-", "Places", "Beta"]]
    actual.text[("1", "1")] = "Two"

    assert compare(expected, actual) == "differs: book code; note caller; note category; note text; verse text"


def test_compare_reports_a_lost_word_break() -> None:
    expected = Reduced()
    expected.text[("1", "1")] = " one\n  two "
    expected.notes = [["f", "+", None, "three four"]]
    actual = Reduced()
    actual.text[("1", "1")] = "one two"
    actual.notes = [["f", "+", None, "three  four"]]
    assert compare(expected, actual) is None

    actual.text[("1", "1")] = "onetwo"
    actual.notes[0][3] = "threefour"
    assert compare(expected, actual) == "differs: note text; verse text"


def test_blocks_break_words_in_parser_and_usx_text(tmp_path: Path) -> None:
    handler = RecordingHandler()
    usfm = "\\id GEN\n\\c 1\n\\p\n\\v 1 one\n\\p two\n\\tr \\tc1 three\\tc2 four\n"
    UsfmParser(usfm, handler, UsfmStylesheet("usfm.sty"), None, False).process_tokens()
    xml_file = tmp_path / "origin.xml"
    xml_file.write_text(
        '<usx><book code="GEN"/><chapter number="1"/><para><verse number="1"/>one</para><para>two</para>'
        "<table><row><cell>three</cell><cell>four</cell></row></table></usx>",
        encoding="utf-8",
    )
    expected = read_expected(xml_file).non_empty_text()
    assert expected[("1", "1")] == "one two three four"
    assert handler.result.non_empty_text() == expected


def test_reported_lines_load_as_a_baseline(tmp_path: Path) -> None:
    problems = report_problems({"case/a": "throws", "case/b": "text lost"}, {"case/b": "throws", "case/c": "throws"})
    baseline = tmp_path / "baseline.tsv"
    baseline.write_text("\n".join(problems) + "\n", encoding="utf-8")
    assert read_baseline(baseline) == {"case/a": "throws", "case/b": "text lost"}


def test_lost_letters_allows_multiline_milestone_attributes() -> None:
    usfm = '\\id GEN\n\\c 1\n\\p\n\\v 22 Before \\qt1-s |sid="qt1_ACT_17:22"\nwho="Paul"\\*After\n'
    handler = RecordingHandler()
    UsfmParser(usfm, handler, UsfmStylesheet("usfm.sty"), None, False).process_tokens()

    assert handler.result.non_empty_text()[("1", "22")] == "Before After"
    assert not lost_letters(usfm, handler)


def test_evaluate_reports_invalid_metadata_and_missing_origin_xml(tmp_path: Path) -> None:
    usfm_file = tmp_path / "origin.usfm"
    usfm_file.write_text("\\id GEN\n\\c 1\n\\p\n\\v 1 Text\n", encoding="utf-8")
    assert evaluate(tmp_path, usfm_file, "") == "invalid metadata: missing <validated>"
    assert (
        evaluate(tmp_path, usfm_file, "<validated>maybe</validated>")
        == "invalid metadata: unexpected <validated> 'maybe'"
    )
    assert evaluate(tmp_path, usfm_file, "<validated>pass</validated>") == "missing origin.xml"


@pytest.mark.parametrize(
    "content",
    [
        "case/a\tonly-two-columns\n",
        "\tdiffers: verse text\treason\n",
        "case/a\t\treason\n",
        "case/a\tdiffers: verse text\treason\textra\n",
        "case/a\tdiffers: verse text\treason\ncase/a\tthrows\tduplicate\n",
    ],
)
def test_read_baseline_rejects_invalid_and_duplicate_lines(tmp_path: Path, content: str) -> None:
    baseline = tmp_path / "baseline.tsv"
    baseline.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        read_baseline(baseline)
