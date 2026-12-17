"""Runs the official USFM test cases (https://github.com/usfm-bible/tcdocs, folder "tests") through the parser and
compares each result with the committed baseline. Skipped unless USFM_TCDOCS_DIR names a local copy of tcdocs.

The baseline belongs to tcdocs commit 48a991e (main, a 3.2 draft): git clone https://github.com/usfm-bible/tcdocs,
git -C tcdocs checkout 48a991e, then set USFM_TCDOCS_DIR to the clone. Another commit may report differences.
To update the baseline, run the test with the variable set, copy the lines it reports as "regression" or "changed"
into baseline.tsv (with a one-line reason) and delete the lines it reports as "unexpected improvement"."""

import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree

import pytest
from testutils.corpora_test_helpers import TEST_DATA_PATH

from machine.corpora import UsfmParser, UsfmParserHandler, UsfmParserState, UsfmStylesheet

ENVIRONMENT_VARIABLE = "USFM_TCDOCS_DIR"
BASELINE_PATH = TEST_DATA_PATH / "usfm-conformance" / "baseline.tsv"

WHITE_SPACE = re.compile("[\\s\u00a0\u200b-\u200f\u2028\u2029\ufeff]+")
MARKER = re.compile(r"\\\+?[A-Za-z0-9\-]+\*?")
ATTRIBUTES = re.compile(r"\|[^\\\n]*")
LETTER = re.compile(r"[^\W\d_]")

Note = Tuple[Optional[str], Optional[str], Optional[str], str]


def normalize(text: str) -> str:
    return WHITE_SPACE.sub("", text)


class Reduced:
    def __init__(self) -> None:
        self.book: Optional[str] = None
        self.sequence: List[Tuple[str, str]] = []
        self.text: Dict[Tuple[str, str], str] = defaultdict(str)
        self.notes: List[List[Optional[str]]] = []

    def non_empty_text(self) -> Dict[Tuple[str, str], str]:
        return {k: v for k, v in self.text.items() if v}


class RecordingHandler(UsfmParserHandler):
    def __init__(self) -> None:
        self.result = Reduced()
        self.letters: Counter = Counter()
        self._chapter = "0"
        self._verse = "0"
        self._note: Optional[List[Optional[str]]] = None

    def start_book(self, state: UsfmParserState, marker: str, code: str) -> None:
        self.result.book = code
        self.letters.update(LETTER.findall(code.lower()))

    def chapter(self, state: UsfmParserState, number: str, marker: str, alt_number: str, pub_number: str) -> None:
        self._chapter, self._verse = number, "0"
        self.result.sequence.append(("c", number))

    def verse(self, state: UsfmParserState, number: str, marker: str, alt_number: str, pub_number: str) -> None:
        self._verse = number
        self.result.sequence.append(("v", number))

    def start_note(self, state: UsfmParserState, marker: str, caller: str, category: str) -> None:
        self._note = [marker, caller, category, ""]
        self.result.notes.append(self._note)
        if caller:
            self.letters.update(LETTER.findall(caller.lower()))

    def end_note(self, state: UsfmParserState, marker: str, closed: bool) -> None:
        self._note = None

    def text(self, state: UsfmParserState, text: str) -> None:
        self.letters.update(LETTER.findall(text.lower()))
        if self._note is not None:
            self._note[3] = (self._note[3] or "") + normalize(text)
        else:
            self.result.text[(self._chapter, self._verse)] += normalize(text)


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
        if tag == "note":
            reduced.notes.append(
                [
                    element.get("style"),
                    element.get("caller"),
                    element.get("category"),
                    normalize("".join(element.itertext())),
                ]
            )
            return
        if element.text and tag != "usx":
            reduced.text[(state["c"], state["v"])] += normalize(element.text)
        for child in element:
            walk(child)
            if child.tail:
                reduced.text[(state["c"], state["v"])] += normalize(child.tail)

    walk(ElementTree.parse(xml_file).getroot())
    return reduced


def compare(expected: Reduced, actual: Reduced) -> Optional[str]:
    if expected.book != actual.book:
        return "differs: book code"
    if expected.sequence != actual.sequence:
        return "differs: chapter/verse sequence"
    if [n[:2] for n in expected.notes] != [n[:2] for n in actual.notes]:
        if len(expected.notes) != len(actual.notes) or [n[0] for n in expected.notes] != [n[0] for n in actual.notes]:
            return "differs: note count/style/caller"
        return "differs: note caller"
    if [n[2] or None for n in expected.notes] != [n[2] or None for n in actual.notes]:
        return "differs: note category"
    if [n[3] for n in expected.notes] != [n[3] for n in actual.notes]:
        return "differs: note text"
    if expected.non_empty_text() != actual.non_empty_text():
        return "differs: verse text"
    return None


def lost_letters(usfm: str, handler: RecordingHandler) -> bool:
    source = ATTRIBUTES.sub(" ", MARKER.sub(" ", usfm)).lower()
    return bool(Counter(LETTER.findall(source)) - handler.letters)


def evaluate(directory: Path, usfm_file: Path, metadata: str) -> Optional[str]:
    match = re.search(r"<validated>(.*?)</validated>", metadata, re.S)
    should_pass = match is not None and match.group(1).strip() == "pass"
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
        return None
    return compare(read_expected(xml_file), handler.result)


def read_baseline() -> Dict[str, str]:
    baseline: Dict[str, str] = {}
    for line in BASELINE_PATH.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            parts = line.split("\t")
            baseline[parts[0]] = parts[1]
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

    expected = read_baseline()
    problems: List[str] = []
    for case_id, result in sorted(actual.items()):
        if case_id not in expected:
            problems.append(f"regression: {case_id} now '{result}' (baseline: matches)")
        elif expected[case_id] != result:
            problems.append(f"changed: {case_id} now '{result}' (baseline: '{expected[case_id]}')")
    for case_id in sorted(set(expected) - set(actual)):
        problems.append(f"unexpected improvement or missing case: {case_id} (baseline: '{expected[case_id]}')")
    assert not problems, "\n".join(problems)
