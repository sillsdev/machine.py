from io import StringIO
from typing import Any, Iterable, List, Optional, Tuple, cast

import pandas as pd
from datasets.arrow_dataset import Dataset

from machine.corpora import (
    AlignedWordPair,
    AlignmentRow,
    DictionaryAlignmentCorpus,
    DictionaryTextCorpus,
    MemoryAlignmentCollection,
    MemoryText,
    ParallelTextCorpus,
    ScriptureRef,
    StandardParallelTextCorpus,
    TextRow,
    TextRowFlags,
)
from machine.scripture import (
    ENGLISH_VERSIFICATION,
    ORIGINAL_VERSIFICATION,
    RUSSIAN_ORTHODOX_VERSIFICATION,
    Versification,
)


def test_get_rows_no_rows() -> None:
    source_corpus = DictionaryTextCorpus()
    target_corpus = DictionaryTextCorpus()
    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus)
    assert not any(parallel_corpus)


def test_get_rows_no_missing_rows() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 .", TextRowFlags.NONE),
                text_row("text1", 2, "source segment 2 ."),
                text_row("text1", 3, "source segment 3 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2, "target segment 2 ."),
                text_row("text1", 3, "target segment 3 .", TextRowFlags.NONE),
            ],
        )
    )
    alignment_corpus = DictionaryAlignmentCorpus(
        MemoryAlignmentCollection(
            "text1",
            [
                alignment_row("text1", 1, AlignedWordPair(0, 0)),
                alignment_row("text1", 2, AlignedWordPair(1, 1)),
                alignment_row("text1", 3, AlignedWordPair(2, 2)),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, alignment_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 3
    assert rows[0].source_refs == [1]
    assert rows[0].target_refs == [1]
    assert rows[0].source_segment == "source segment 1 .".split()
    assert rows[0].target_segment == "target segment 1 .".split()
    assert not rows[0].is_source_sentence_start
    assert rows[0].is_target_sentence_start
    assert set_equals(rows[0].aligned_word_pairs, [AlignedWordPair(0, 0)])
    assert rows[2].source_refs == [3]
    assert rows[2].target_refs == [3]
    assert rows[2].source_segment == "source segment 3 .".split()
    assert rows[2].target_segment == "target segment 3 .".split()
    assert rows[2].is_source_sentence_start
    assert not rows[2].is_target_sentence_start
    assert set_equals(rows[2].aligned_word_pairs, [AlignedWordPair(2, 2)])


def test_get_rows_missing_middle_target_rows() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row("text1", 2, "source segment 2 ."),
                text_row("text1", 3, "source segment 3 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 3, "target segment 3 ."),
            ],
        )
    )
    alignment_corpus = DictionaryAlignmentCorpus(
        MemoryAlignmentCollection(
            "text1",
            [
                alignment_row("text1", 1, AlignedWordPair(0, 0)),
                alignment_row("text1", 3, AlignedWordPair(2, 2)),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, alignment_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 2
    assert rows[0].source_refs == [1]
    assert rows[0].target_refs == [1]
    assert rows[0].source_segment == "source segment 1 .".split()
    assert rows[0].target_segment == "target segment 1 .".split()
    assert set_equals(rows[0].aligned_word_pairs, [AlignedWordPair(0, 0)])
    assert rows[1].source_refs == [3]
    assert rows[1].target_refs == [3]
    assert rows[1].source_segment == "source segment 3 .".split()
    assert rows[1].target_segment == "target segment 3 .".split()
    assert set_equals(rows[1].aligned_word_pairs, [AlignedWordPair(2, 2)])


def test_get_rows_missing_middle_source_row() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row("text1", 3, "source segment 3 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2, "target segment 2 ."),
                text_row("text1", 3, "target segment 3 ."),
            ],
        )
    )
    alignment_corpus = DictionaryAlignmentCorpus(
        MemoryAlignmentCollection(
            "text1",
            [
                alignment_row("text1", 1, AlignedWordPair(0, 0)),
                alignment_row("text1", 3, AlignedWordPair(2, 2)),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, alignment_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 2
    assert rows[0].source_refs == [1]
    assert rows[0].target_refs == [1]
    assert rows[0].source_segment == "source segment 1 .".split()
    assert rows[0].target_segment == "target segment 1 .".split()
    assert set_equals(rows[0].aligned_word_pairs, [AlignedWordPair(0, 0)])
    assert rows[1].source_refs == [3]
    assert rows[1].target_refs == [3]
    assert rows[1].source_segment == "source segment 3 .".split()
    assert rows[1].target_segment == "target segment 3 .".split()
    assert set_equals(rows[1].aligned_word_pairs, [AlignedWordPair(2, 2)])


def test_get_rows_missing_last_target_row() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row("text1", 2, "source segment 2 ."),
                text_row("text1", 3, "source segment 3 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2, "target segment 2 ."),
            ],
        )
    )
    alignment_corpus = DictionaryAlignmentCorpus(
        MemoryAlignmentCollection(
            "text1",
            [
                alignment_row("text1", 1, AlignedWordPair(0, 0)),
                alignment_row("text1", 2, AlignedWordPair(1, 1)),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, alignment_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 2
    assert rows[0].source_refs == [1]
    assert rows[0].target_refs == [1]
    assert rows[0].source_segment == "source segment 1 .".split()
    assert rows[0].target_segment == "target segment 1 .".split()
    assert set_equals(rows[0].aligned_word_pairs, [AlignedWordPair(0, 0)])
    assert rows[1].source_refs == [2]
    assert rows[1].target_refs == [2]
    assert rows[1].source_segment == "source segment 2 .".split()
    assert rows[1].target_segment == "target segment 2 .".split()
    assert set_equals(rows[1].aligned_word_pairs, [AlignedWordPair(1, 1)])


def test_get_rows_missing_last_source_row() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row("text1", 2, "source segment 2 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2, "target segment 2 ."),
                text_row("text1", 3, "target segment 3 ."),
            ],
        )
    )
    alignment_corpus = DictionaryAlignmentCorpus(
        MemoryAlignmentCollection(
            "text1",
            [
                alignment_row("text1", 1, AlignedWordPair(0, 0)),
                alignment_row("text1", 2, AlignedWordPair(1, 1)),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, alignment_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 2
    assert rows[0].source_refs == [1]
    assert rows[0].target_refs == [1]
    assert rows[0].source_segment == "source segment 1 .".split()
    assert rows[0].target_segment == "target segment 1 .".split()
    assert set_equals(rows[0].aligned_word_pairs, [AlignedWordPair(0, 0)])
    assert rows[1].source_refs == [2]
    assert rows[1].target_refs == [2]
    assert rows[1].source_segment == "source segment 2 .".split()
    assert rows[1].target_segment == "target segment 2 .".split()
    assert set_equals(rows[1].aligned_word_pairs, [AlignedWordPair(1, 1)])


def test_get_rows_missing_first_target_row() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row("text1", 2, "source segment 2 ."),
                text_row("text1", 3, "source segment 3 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 2, "target segment 2 ."),
                text_row("text1", 3, "target segment 3 ."),
            ],
        )
    )
    alignment_corpus = DictionaryAlignmentCorpus(
        MemoryAlignmentCollection(
            "text1",
            [
                alignment_row("text1", 2, AlignedWordPair(1, 1)),
                alignment_row("text1", 3, AlignedWordPair(2, 2)),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, alignment_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 2
    assert rows[0].source_refs == [2]
    assert rows[0].target_refs == [2]
    assert rows[0].source_segment == "source segment 2 .".split()
    assert rows[0].target_segment == "target segment 2 .".split()
    assert set_equals(rows[0].aligned_word_pairs, [AlignedWordPair(1, 1)])
    assert rows[1].source_refs == [3]
    assert rows[1].target_refs == [3]
    assert rows[1].source_segment == "source segment 3 .".split()
    assert rows[1].target_segment == "target segment 3 .".split()
    assert set_equals(rows[1].aligned_word_pairs, [AlignedWordPair(2, 2)])


def test_get_rows_missing_first_source_row() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 2, "source segment 2 ."),
                text_row("text1", 3, "source segment 3 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2, "target segment 2 ."),
                text_row("text1", 3, "target segment 3 ."),
            ],
        )
    )
    alignment_corpus = DictionaryAlignmentCorpus(
        MemoryAlignmentCollection(
            "text1",
            [
                alignment_row("text1", 2, AlignedWordPair(1, 1)),
                alignment_row("text1", 3, AlignedWordPair(2, 2)),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, alignment_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 2
    assert rows[0].source_refs == [2]
    assert rows[0].target_refs == [2]
    assert rows[0].source_segment == "source segment 2 .".split()
    assert rows[0].target_segment == "target segment 2 .".split()
    assert set_equals(rows[0].aligned_word_pairs, [AlignedWordPair(1, 1)])
    assert rows[1].source_refs == [3]
    assert rows[1].target_refs == [3]
    assert rows[1].source_segment == "source segment 3 .".split()
    assert rows[1].target_segment == "target segment 3 .".split()
    assert set_equals(rows[1].aligned_word_pairs, [AlignedWordPair(2, 2)])


def test_get_rows_range() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row(
                    "text1",
                    2,
                    "source segment 2 . source segment 3 .",
                    TextRowFlags.IN_RANGE | TextRowFlags.RANGE_START,
                ),
                text_row("text1", 3, flags=TextRowFlags.IN_RANGE),
                text_row("text1", 4, "source segment 4 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2, "target segment 2 ."),
                text_row("text1", 3, "target segment 3 ."),
                text_row("text1", 4, "target segment 4 ."),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 3
    assert rows[1].source_refs == [2, 3]
    assert rows[1].target_refs == [2, 3]
    assert rows[1].source_segment == "source segment 2 . source segment 3 .".split()
    assert rows[1].target_segment == "target segment 2 . target segment 3 .".split()
    assert not rows[1].is_source_sentence_start
    assert rows[1].is_target_sentence_start


def test_get_rows_overlapping_ranges() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row(
                    "text1",
                    2,
                    "source segment 2 . source segment 3 .",
                    TextRowFlags.SENTENCE_START | TextRowFlags.IN_RANGE | TextRowFlags.RANGE_START,
                ),
                text_row("text1", 3, flags=TextRowFlags.IN_RANGE),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row(
                    "text1",
                    1,
                    "target segment 1 . target segment 2 .",
                    TextRowFlags.SENTENCE_START | TextRowFlags.IN_RANGE | TextRowFlags.RANGE_START,
                ),
                text_row("text1", 2, flags=TextRowFlags.IN_RANGE),
                text_row("text1", 3, "target segment 3 ."),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 1
    assert rows[0].source_refs == [1, 2, 3]
    assert rows[0].target_refs == [1, 2, 3]
    assert rows[0].source_segment == "source segment 1 . source segment 2 . source segment 3 .".split()
    assert rows[0].target_segment == "target segment 1 . target segment 2 . target segment 3 .".split()
    assert rows[0].is_source_sentence_start
    assert rows[0].is_target_sentence_start


def test_get_rows_adjacent_ranges_same_text() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row(
                    "text1",
                    1,
                    "source segment 1 . source segment 2 .",
                    TextRowFlags.IN_RANGE | TextRowFlags.RANGE_START,
                ),
                text_row("text1", 2, flags=TextRowFlags.IN_RANGE),
                text_row(
                    "text1",
                    3,
                    "source segment 3 . source segment 4 .",
                    TextRowFlags.SENTENCE_START | TextRowFlags.IN_RANGE | TextRowFlags.RANGE_START,
                ),
                text_row("text1", 4, flags=TextRowFlags.IN_RANGE),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 .", TextRowFlags.NONE),
                text_row("text1", 2, "target segment 2 ."),
                text_row("text1", 3, "target segment 3 ."),
                text_row("text1", 4, "target segment 4 ."),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 2
    assert rows[0].source_refs == [1, 2]
    assert rows[0].target_refs == [1, 2]
    assert rows[0].source_segment == "source segment 1 . source segment 2 .".split()
    assert rows[0].target_segment == "target segment 1 . target segment 2 .".split()
    assert not rows[0].is_source_sentence_start
    assert not rows[0].is_target_sentence_start
    assert rows[1].source_refs == [3, 4]
    assert rows[1].target_refs == [3, 4]
    assert rows[1].source_segment == "source segment 3 . source segment 4 .".split()
    assert rows[1].target_segment == "target segment 3 . target segment 4 .".split()
    assert rows[1].is_source_sentence_start
    assert rows[1].is_target_sentence_start


def test_get_rows_adjacent_ranges_different_texts() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row(
                    "text1",
                    1,
                    "source segment 1 . source segment 2 .",
                    TextRowFlags.SENTENCE_START | TextRowFlags.IN_RANGE | TextRowFlags.RANGE_START,
                ),
                text_row("text1", 2, flags=TextRowFlags.IN_RANGE),
                text_row("text1", 3, "source segment 3 ."),
                text_row("text1", 4, "source segment 4 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2, "target segment 2 ."),
                text_row(
                    "text1",
                    3,
                    "target segment 3 . target segment 4 .",
                    TextRowFlags.SENTENCE_START | TextRowFlags.IN_RANGE | TextRowFlags.RANGE_START,
                ),
                text_row("text1", 4, flags=TextRowFlags.IN_RANGE),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 2
    assert rows[0].source_refs == [1, 2]
    assert rows[0].target_refs == [1, 2]
    assert rows[0].source_segment == "source segment 1 . source segment 2 .".split()
    assert rows[0].target_segment == "target segment 1 . target segment 2 .".split()
    assert rows[1].source_refs == [3, 4]
    assert rows[1].target_refs == [3, 4]
    assert rows[1].source_segment == "source segment 3 . source segment 4 .".split()
    assert rows[1].target_segment == "target segment 3 . target segment 4 .".split()


def test_get_segments_all_source_rows() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row("text1", 2, "source segment 2 ."),
                text_row("text1", 3, "source segment 3 ."),
                text_row("text1", 4, "source segment 4 ."),
            ],
        ),
        MemoryText(
            "text2",
            [
                text_row("text2", 5, "source segment 5 ."),
            ],
        ),
        MemoryText(
            "text3",
            [
                text_row("text3", 6, "source segment 6 ."),
                text_row("text3", 7, "source segment 7 ."),
            ],
        ),
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 3, "target segment 3 ."),
                text_row("text1", 4, "target segment 4 ."),
            ],
        ),
        MemoryText(
            "text3",
            [
                text_row("text3", 6, "target segment 6 ."),
                text_row("text3", 7, "target segment 7 ."),
            ],
        ),
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, all_source_rows=True)
    rows = list(parallel_corpus)
    assert len(rows) == 7
    assert rows[1].source_refs == [2]
    assert rows[1].target_refs == [2]
    assert rows[1].source_segment == "source segment 2 .".split()
    assert rows[1].target_segment == []

    assert rows[4].source_refs == [5]
    assert rows[4].target_refs == [5]
    assert rows[4].source_segment == "source segment 5 .".split()
    assert rows[4].target_segment == []


def test_get_segments_missing_text() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [text_row("text1", 1, "source segment 1 .")],
        ),
        MemoryText(
            "text2",
            [text_row("text2", 2, "source segment 2 .")],
        ),
        MemoryText(
            "text3",
            [text_row("text3", 3, "source segment 3 .")],
        ),
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [text_row("text1", 1, "target segment 1 .")],
        ),
        MemoryText(
            "text3",
            [text_row("text3", 3, "target segment 3 .")],
        ),
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 2
    assert rows[0].source_refs == [1]
    assert rows[0].target_refs == [1]
    assert rows[0].source_segment == "source segment 1 .".split()
    assert rows[0].target_segment == "target segment 1 .".split()

    assert rows[1].source_refs == [3]
    assert rows[1].target_refs == [3]
    assert rows[1].source_segment == "source segment 3 .".split()
    assert rows[1].target_segment == "target segment 3 .".split()


def test_get_segments_range_all_target_rows() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row(
                    "text1",
                    2,
                    "source segment 2 . source segment 3 .",
                    TextRowFlags.SENTENCE_START | TextRowFlags.IN_RANGE | TextRowFlags.RANGE_START,
                ),
                text_row("text1", 3, flags=TextRowFlags.IN_RANGE),
                text_row("text1", 4, "source segment 4 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2, "target segment 2 ."),
                text_row("text1", 3, "target segment 3 ."),
                text_row("text1", 4, "target segment 4 ."),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, all_target_rows=True)
    rows = list(parallel_corpus)
    assert len(rows) == 4
    assert rows[1].source_refs == [2]
    assert rows[1].target_refs == [2]
    assert rows[1].source_segment == "source segment 2 . source segment 3 .".split()
    assert rows[1].is_source_in_range
    assert rows[1].is_source_range_start
    assert rows[1].target_segment == "target segment 2 .".split()
    assert rows[2].source_refs == [3]
    assert rows[2].target_refs == [3]
    assert not any(rows[2].source_segment)
    assert rows[2].is_source_in_range
    assert not rows[2].is_source_range_start
    assert rows[2].target_segment == "target segment 3 .".split()


def test_get_rows_same_ref_middle_many_to_many() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row("text1", 2, "source segment 2-1 ."),
                text_row("text1", 2, "source segment 2-2 ."),
                text_row("text1", 3, "source segment 3 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2, "target segment 2-1 ."),
                text_row("text1", 2, "target segment 2-2 ."),
                text_row("text1", 3, "target segment 3 ."),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 6
    assert rows[1].source_refs == [2]
    assert rows[1].target_refs == [2]
    assert rows[1].source_segment == "source segment 2-1 .".split()
    assert rows[1].target_segment == "target segment 2-1 .".split()
    assert rows[2].source_refs == [2]
    assert rows[2].target_refs == [2]
    assert rows[2].source_segment == "source segment 2-1 .".split()
    assert rows[2].target_segment == "target segment 2-2 .".split()
    assert rows[3].source_refs == [2]
    assert rows[3].target_refs == [2]
    assert rows[3].source_segment == "source segment 2-2 .".split()
    assert rows[3].target_segment == "target segment 2-1 .".split()
    assert rows[4].source_refs == [2]
    assert rows[4].target_refs == [2]
    assert rows[4].source_segment == "source segment 2-2 .".split()
    assert rows[4].target_segment == "target segment 2-2 .".split()


def test_get_segments_same_ref_middle_one_to_many() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row("text1", 2, "source segment 2 ."),
                text_row("text1", 3, "source segment 3 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2, "target segment 2-1 ."),
                text_row("text1", 2, "target segment 2-2 ."),
                text_row("text1", 3, "target segment 3 ."),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, all_target_rows=True)
    rows = list(parallel_corpus)
    assert len(rows) == 4
    assert rows[1].source_refs == [2]
    assert rows[1].target_refs == [2]
    assert rows[1].source_segment == "source segment 2 .".split()
    assert rows[1].target_segment == "target segment 2-1 .".split()
    assert rows[2].source_refs == [2]
    assert rows[2].target_refs == [2]
    assert rows[2].source_segment == "source segment 2 .".split()
    assert rows[2].target_segment == "target segment 2-2 .".split()


def test_get_segments_same_ref_middle_many_to_one() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row("text1", 2, "source segment 2-1 ."),
                text_row("text1", 2, "source segment 2-2 ."),
                text_row("text1", 3, "source segment 3 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2, "target segment 2 ."),
                text_row("text1", 3, "target segment 3 ."),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, all_source_rows=True)
    rows = list(parallel_corpus)
    assert len(rows) == 4
    assert rows[1].source_refs == [2]
    assert rows[1].target_refs == [2]
    assert rows[1].source_segment == "source segment 2-1 .".split()
    assert rows[1].target_segment == "target segment 2 .".split()
    assert rows[2].source_refs == [2]
    assert rows[2].target_refs == [2]
    assert rows[2].source_segment == "source segment 2-2 .".split()
    assert rows[2].target_segment == "target segment 2 .".split()


def test_get_segments_same_ref_last_one_to_many() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row("text1", 2, "source segment 2 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2, "target segment 2-1 ."),
                text_row("text1", 2, "target segment 2-2 ."),
                text_row("text1", 3, "target segment 3 ."),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, all_target_rows=True)
    rows = list(parallel_corpus)
    assert len(rows) == 4
    assert rows[1].source_refs == [2]
    assert rows[1].target_refs == [2]
    assert rows[1].source_segment == "source segment 2 .".split()
    assert rows[1].target_segment == "target segment 2-1 .".split()
    assert rows[2].source_refs == [2]
    assert rows[2].target_refs == [2]
    assert rows[2].source_segment == "source segment 2 .".split()
    assert rows[2].target_segment == "target segment 2-2 .".split()


def test_get_segments_same_ref_last_many_to_one() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row("text1", 2, "source segment 2-1 ."),
                text_row("text1", 2, "source segment 2-2 ."),
                text_row("text1", 3, "source segment 3 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2, "target segment 2 ."),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, all_source_rows=True)
    rows = list(parallel_corpus)
    assert len(rows) == 4
    assert rows[1].source_refs == [2]
    assert rows[1].target_refs == [2]
    assert rows[1].source_segment == "source segment 2-1 .".split()
    assert rows[1].target_segment == "target segment 2 .".split()
    assert rows[2].source_refs == [2]
    assert rows[2].target_refs == [2]
    assert rows[2].source_segment == "source segment 2-2 .".split()
    assert rows[2].target_segment == "target segment 2 .".split()


def test_get_segments_same_verse_ref_one_to_many() -> None:
    stream = StringIO("&MAT 1:2-3 = MAT 1:2\n" "MAT 1:4 = MAT 1:3\n")
    versification = Versification("custom", "vers.txt", ENGLISH_VERSIFICATION)
    versification = Versification.parse(stream, "vers.txt", versification, "custom")

    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "MAT",
            [
                text_row(
                    "MAT",
                    ScriptureRef.parse("MAT 1:1", ORIGINAL_VERSIFICATION),
                    "source chapter one, verse one .",
                ),
                text_row(
                    "MAT",
                    ScriptureRef.parse("MAT 1:2", ORIGINAL_VERSIFICATION),
                    "source chapter one, verse two .",
                ),
                text_row(
                    "MAT",
                    ScriptureRef.parse("MAT 1:3", ORIGINAL_VERSIFICATION),
                    "source chapter one, verse three .",
                ),
            ],
        )
    )
    source_corpus.versification = ORIGINAL_VERSIFICATION

    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "MAT",
            [
                text_row("MAT", ScriptureRef.parse("MAT 1:1", versification), "target chapter one, verse one ."),
                text_row(
                    "MAT",
                    ScriptureRef.parse("MAT 1:2", versification),
                    "target chapter one, verse two . target chapter one, verse three .",
                    TextRowFlags.SENTENCE_START | TextRowFlags.IN_RANGE | TextRowFlags.RANGE_START,
                ),
                text_row("MAT", ScriptureRef.parse("MAT 1:3", versification), flags=TextRowFlags.IN_RANGE),
                text_row("MAT", ScriptureRef.parse("MAT 1:4", versification), "target chapter one, verse four ."),
            ],
        )
    )
    target_corpus.versification = versification

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 3
    assert rows[1].source_refs == [ScriptureRef.parse("MAT 1:2", ORIGINAL_VERSIFICATION)]
    assert rows[1].target_refs == [
        ScriptureRef.parse("MAT 1:2", versification),
        ScriptureRef.parse("MAT 1:3", versification),
    ]
    assert rows[1].source_segment == "source chapter one, verse two .".split()
    assert rows[1].target_segment == "target chapter one, verse two . target chapter one, verse three .".split()


def test_get_rows_verse_ref_out_of_order() -> None:
    stream = StringIO("&MAT 1:4-5 = MAT 1:4\nMAT 1:2 = MAT 1:3\nMAT 1:3 = MAT 1:2\n")
    versification = Versification("custom", "vers.txt", ENGLISH_VERSIFICATION)
    versification = Versification.parse(stream, "vers.txt", versification, "custom")

    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "MAT",
            [
                text_row(
                    "MAT",
                    ScriptureRef.parse("MAT 1:1", ORIGINAL_VERSIFICATION),
                    "source chapter one, verse one .",
                ),
                text_row(
                    "MAT",
                    ScriptureRef.parse("MAT 1:2", ORIGINAL_VERSIFICATION),
                    "source chapter one, verse two .",
                ),
                text_row(
                    "MAT",
                    ScriptureRef.parse("MAT 1:3", ORIGINAL_VERSIFICATION),
                    "source chapter one, verse three .",
                ),
                text_row(
                    "MAT",
                    ScriptureRef.parse("MAT 1:4", ORIGINAL_VERSIFICATION),
                    "source chapter one, verse four .",
                ),
            ],
        )
    )
    source_corpus.versification = ORIGINAL_VERSIFICATION

    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "MAT",
            [
                text_row("MAT", ScriptureRef.parse("MAT 1:1", versification), "target chapter one, verse one ."),
                text_row("MAT", ScriptureRef.parse("MAT 1:2", versification), "target chapter one, verse two ."),
                text_row("MAT", ScriptureRef.parse("MAT 1:3", versification), "target chapter one, verse three ."),
                text_row("MAT", ScriptureRef.parse("MAT 1:4", versification), "target chapter one, verse four ."),
                text_row("MAT", ScriptureRef.parse("MAT 1:5", versification), "target chapter one, verse five ."),
            ],
        )
    )
    target_corpus.versification = versification

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus)
    rows = list(parallel_corpus)
    assert len(rows) == 4

    assert rows[1].source_refs == [ScriptureRef.parse("MAT 1:2", ORIGINAL_VERSIFICATION)]
    assert rows[1].target_refs == [ScriptureRef.parse("MAT 1:3", versification)]
    assert rows[1].source_segment == "source chapter one, verse two .".split()
    assert rows[1].target_segment == "target chapter one, verse three .".split()

    assert rows[2].source_refs == [ScriptureRef.parse("MAT 1:3", ORIGINAL_VERSIFICATION)]
    assert rows[2].target_refs == [ScriptureRef.parse("MAT 1:2", versification)]
    assert rows[2].source_segment == "source chapter one, verse three .".split()
    assert rows[2].target_segment == "target chapter one, verse two .".split()

    assert rows[3].source_refs == [ScriptureRef.parse("MAT 1:4", ORIGINAL_VERSIFICATION)]
    assert rows[3].target_refs == [
        ScriptureRef.parse("MAT 1:4", versification),
        ScriptureRef.parse("MAT 1:5", versification),
    ]
    assert rows[3].source_segment == "source chapter one, verse four .".split()
    assert rows[3].target_segment == "target chapter one, verse four . target chapter one, verse five .".split()


def test_get_rows_different_versifications_with_extra_verse():
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "NUM",
            [
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:16", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse sixteen .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:17", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse seventeen .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:18", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse eighteen .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:19", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse nineteen .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:20", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse twenty .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:21", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse twenty one .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:22", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse twenty two .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:23", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse twenty three .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:24", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse twenty four .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:25", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse twenty five .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:26", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse twenty six .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:27", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse twenty seven .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:28", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse twenty eight .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 18:1", ORIGINAL_VERSIFICATION),
                    "source chapter eighteen, verse one .",
                ),
            ],
        )
    )
    source_corpus.versification = ORIGINAL_VERSIFICATION

    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "NUM",
            [
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:12", ENGLISH_VERSIFICATION),
                    "target chapter seventeen, verse twelve .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:13", ENGLISH_VERSIFICATION),
                    "target chapter seventeen, verse thirteen .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:16", ENGLISH_VERSIFICATION),
                    "target chapter seventeen, verse sixteen .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 18:1", ENGLISH_VERSIFICATION),
                    "target chapter eighteen, verse one .",
                ),
            ],
        )
    )
    target_corpus.versification = ENGLISH_VERSIFICATION

    # English vs. Original
    # NUM 16:36-50 = NUM 17:1-15
    # NUM 17:1-13 = NUM 17:16-28
    parallel_corpus = source_corpus.align_rows(target_corpus, all_source_rows=True)
    rows = list(parallel_corpus.get_rows())

    assert len(rows) == 14


def test_get_rows_different_versifications_with_double_mapping():
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "ESG",
            [
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:17", ORIGINAL_VERSIFICATION),
                    "source chapter four, verse seventeen .",
                ),
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:18", ORIGINAL_VERSIFICATION),
                    "source chapter four, verse eighteen .",
                ),
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:19", ORIGINAL_VERSIFICATION),
                    "source chapter four, verse nineteen .",
                ),
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:20", ORIGINAL_VERSIFICATION),
                    "source chapter four, verse twenty .",
                ),
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:21", ORIGINAL_VERSIFICATION),
                    "target chapter four, verse twenty one .",
                ),
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:22", ORIGINAL_VERSIFICATION),
                    "source chapter four, verse twenty two .",
                ),
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:23", ORIGINAL_VERSIFICATION),
                    "source chapter four, verse twenty three .",
                ),
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:24", ORIGINAL_VERSIFICATION),
                    "source chapter four, verse twenty four .",
                ),
            ],
        )
    )
    source_corpus.versification = ORIGINAL_VERSIFICATION

    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "ESG",
            [
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:17", ENGLISH_VERSIFICATION),
                    "target chapter four, verse seventeen .",
                ),
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:18", ENGLISH_VERSIFICATION),
                    "target chapter four, verse eighteen .",
                ),
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:19", ENGLISH_VERSIFICATION),
                    "target chapter four, verse nineteen .",
                ),
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:20", ENGLISH_VERSIFICATION),
                    "target chapter four, verse twenty .",
                ),
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:21", ENGLISH_VERSIFICATION),
                    "target chapter four, verse twenty one .",
                ),
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:22", ENGLISH_VERSIFICATION),
                    "target chapter four, verse twenty two .",
                ),
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:23", ENGLISH_VERSIFICATION),
                    "target chapter four, verse twenty three .",
                ),
                text_row(
                    "ESG",
                    ScriptureRef.parse("ESG 4:24", ENGLISH_VERSIFICATION),
                    "target chapter four, verse twenty four .",
                ),
            ],
        )
    )
    target_corpus.versification = ENGLISH_VERSIFICATION

    # English vs. Original
    # ESG 4:18 = ESG 4:17a
    # ESG 4:19 = ESG 4:17b
    # ESG 4:20 = ESG 4:17c
    # ESG 4:21 = ESG 4:17c
    # ESG 4:22 = ESG 4:17d
    # ESG 4:23 = ESG 4:17d
    # ESG 4:24 = ESG 4:17e
    parallel_corpus = source_corpus.align_rows(target_corpus, all_source_rows=True)
    rows = list(parallel_corpus.get_rows())

    assert (
        len(rows) == 8 + 7
    )  # 17 aligns to every row (8) and then every other row also aligns to the row with the same reference (7)


def test_get_rows_source_only_row_inside_target_range() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "1CH",
            [
                text_row("1CH", ScriptureRef.parse(f"1CH 12:{v}", ORIGINAL_VERSIFICATION), f"source verse {v} .")
                for v in range(3, 8)
            ],
        )
    )
    source_corpus.versification = ORIGINAL_VERSIFICATION

    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "1CH",
            [
                text_row(
                    "1CH",
                    ScriptureRef.parse("1CH 12:3", ENGLISH_VERSIFICATION),
                    "target verses three to five .",
                    TextRowFlags.SENTENCE_START | TextRowFlags.IN_RANGE | TextRowFlags.RANGE_START,
                ),
                text_row("1CH", ScriptureRef.parse("1CH 12:4", ENGLISH_VERSIFICATION), flags=TextRowFlags.IN_RANGE),
                text_row("1CH", ScriptureRef.parse("1CH 12:5", ENGLISH_VERSIFICATION), flags=TextRowFlags.IN_RANGE),
                text_row("1CH", ScriptureRef.parse("1CH 12:6", ENGLISH_VERSIFICATION), "target verse six ."),
            ],
        )
    )
    target_corpus.versification = ENGLISH_VERSIFICATION

    # English 1CH 12:4 is Original 12:5, so Original 12:4 pairs with no target row.
    rows = list(StandardParallelTextCorpus(source_corpus, target_corpus, all_source_rows=True))

    assert len(rows) == 5
    assert rows[1].source_refs == [ScriptureRef.parse("1CH 12:4", ORIGINAL_VERSIFICATION)]
    assert rows[1].target_refs == [ScriptureRef.parse("1CH 12:4", ENGLISH_VERSIFICATION)]
    assert rows[1].target_segment == []
    assert rows[1].is_target_in_range and not rows[1].is_target_range_start
    assert rows[2].source_refs == [ScriptureRef.parse("1CH 12:5", ORIGINAL_VERSIFICATION)]
    assert rows[2].target_refs == [ScriptureRef.parse("1CH 12:4", ENGLISH_VERSIFICATION)]
    assert rows[2].is_target_in_range
    assert rows[4].source_refs == [ScriptureRef.parse("1CH 12:7", ORIGINAL_VERSIFICATION)]
    assert rows[4].target_segment == "target verse six .".split()
    assert not rows[4].is_target_in_range


def test_get_rows_different_versifications_with_verse_segments():
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "NUM",
            [
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:1a", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse one a .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:1b", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse one b .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:2", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse two .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:3", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse three .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 17:4", ORIGINAL_VERSIFICATION),
                    "source chapter seventeen, verse four .",
                ),
            ],
        )
    )
    source_corpus.versification = ORIGINAL_VERSIFICATION

    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "NUM",
            [
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 16:36", ENGLISH_VERSIFICATION),
                    "target chapter sixteen, verse thirty six .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 16:37", ENGLISH_VERSIFICATION),
                    "target chapter sixteen, verse thirty seven .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 16:38", ENGLISH_VERSIFICATION),
                    "target chapter sixteen, verse thirty eight .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 16:39a", ENGLISH_VERSIFICATION),
                    "target chapter sixteen, verse thirty nine a .",
                ),
                text_row(
                    "NUM",
                    ScriptureRef.parse("NUM 16:39b", ENGLISH_VERSIFICATION),
                    "target chapter sixteen, verse thirty nine b .",
                ),
            ],
        )
    )
    target_corpus.versification = ENGLISH_VERSIFICATION

    # English vs. Original
    # NUM 16:36-50 = NUM 17:1-15
    # NUM 17:1-13 = NUM 17:16-28
    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus)
    rows = list(parallel_corpus.get_rows())

    assert len(rows) == 6

    assert rows[0].source_refs == [ScriptureRef.parse("NUM 17:1a", ORIGINAL_VERSIFICATION)]
    assert rows[0].target_refs == [ScriptureRef.parse("NUM 16:36", ENGLISH_VERSIFICATION)]
    assert rows[0].source_segment == "source chapter seventeen, verse one a .".split()
    assert rows[0].target_segment == "target chapter sixteen, verse thirty six .".split()

    assert rows[1].source_refs == [ScriptureRef.parse("NUM 17:1b", ORIGINAL_VERSIFICATION)]
    assert rows[1].target_refs == [ScriptureRef.parse("NUM 16:36", ENGLISH_VERSIFICATION)]
    assert rows[1].source_segment == "source chapter seventeen, verse one b .".split()
    assert rows[1].target_segment == "target chapter sixteen, verse thirty six .".split()

    assert rows[2].source_refs == [ScriptureRef.parse("NUM 17:2", ORIGINAL_VERSIFICATION)]
    assert rows[2].target_refs == [ScriptureRef.parse("NUM 16:37", ENGLISH_VERSIFICATION)]
    assert rows[2].source_segment == "source chapter seventeen, verse two .".split()
    assert rows[2].target_segment == "target chapter sixteen, verse thirty seven .".split()

    assert rows[3].source_refs == [ScriptureRef.parse("NUM 17:3", ORIGINAL_VERSIFICATION)]
    assert rows[3].target_refs == [ScriptureRef.parse("NUM 16:38", ENGLISH_VERSIFICATION)]
    assert rows[3].source_segment == "source chapter seventeen, verse three .".split()
    assert rows[3].target_segment == "target chapter sixteen, verse thirty eight .".split()

    assert rows[4].source_refs == [ScriptureRef.parse("NUM 17:4", ORIGINAL_VERSIFICATION)]
    assert rows[4].target_refs == [ScriptureRef.parse("NUM 16:39a", ENGLISH_VERSIFICATION)]
    assert rows[4].source_segment == "source chapter seventeen, verse four .".split()
    assert rows[4].target_segment == "target chapter sixteen, verse thirty nine a .".split()

    assert rows[5].source_refs == [ScriptureRef.parse("NUM 17:4", ORIGINAL_VERSIFICATION)]
    assert rows[5].target_refs == [ScriptureRef.parse("NUM 16:39b", ENGLISH_VERSIFICATION)]
    assert rows[5].source_segment == "source chapter seventeen, verse four .".split()
    assert rows[5].target_segment == "target chapter sixteen, verse thirty nine b .".split()


def test_get_rows_different_versifications_with_cross_book_mappings():
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "DAN",
            [
                text_row(
                    "DAN",
                    ScriptureRef.parse("DAN 3:23", ORIGINAL_VERSIFICATION),
                    "DAN source chapter three, verse twenty three .",
                ),
                text_row(
                    "DAN",
                    ScriptureRef.parse("DAN 3:24", ORIGINAL_VERSIFICATION),
                    "DAN source chapter three, verse twenty four .",
                ),
            ],
        ),
        MemoryText(
            "S3Y",
            [
                text_row(
                    "S3Y",
                    ScriptureRef.parse("S3Y 1:1", ORIGINAL_VERSIFICATION),
                    "S3Y source chapter one, verse one .",
                ),
                text_row(
                    "S3Y",
                    ScriptureRef.parse("S3Y 1:68", ORIGINAL_VERSIFICATION),
                    "S3Y source chapter one, verse sixty eight .",
                ),
            ],
        ),
    )
    source_corpus.versification = ORIGINAL_VERSIFICATION

    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "DAN",
            [
                text_row(
                    "DAN",
                    ScriptureRef.parse("DAN 3:23", RUSSIAN_ORTHODOX_VERSIFICATION),
                    "DAN target chapter three, verse twenty three .",
                ),
                text_row(
                    "DAN",
                    ScriptureRef.parse("DAN 3:24", RUSSIAN_ORTHODOX_VERSIFICATION),
                    "DAN target chapter three, verse twenty four .",
                ),
                text_row(
                    "DAN",
                    ScriptureRef.parse("DAN 3:90", RUSSIAN_ORTHODOX_VERSIFICATION),
                    "DAN target chapter three, verse ninety .",
                ),
                text_row(
                    "DAN",
                    ScriptureRef.parse("DAN 3:91", RUSSIAN_ORTHODOX_VERSIFICATION),
                    "DAN target chapter three, verse ninety one .",
                ),
            ],
        )
    )
    target_corpus.versification = RUSSIAN_ORTHODOX_VERSIFICATION

    # Russian Orthodox vs. Original
    # DAN 3:24-90 = DAG 3:24-90
    # DAN 3:91-100 = DAN 3:24-33
    # Original
    # S3Y 1:1-29 = DAG 3:24-52
    # ...
    # S3Y 1:38-68 = DAG 3:60-90

    parallel_corpus = source_corpus.align_rows(target_corpus, all_source_rows=True)
    rows = list(parallel_corpus.get_rows())

    assert len(rows) == 4

    assert rows[0].source_refs == [ScriptureRef.parse("DAN 3:23", ORIGINAL_VERSIFICATION)]
    assert rows[0].target_refs == [ScriptureRef.parse("DAN 3:23", RUSSIAN_ORTHODOX_VERSIFICATION)]
    assert rows[0].source_segment == "DAN source chapter three, verse twenty three .".split()
    assert rows[0].target_segment == "DAN target chapter three, verse twenty three .".split()

    assert rows[1].source_refs == [ScriptureRef.parse("DAN 3:24", ORIGINAL_VERSIFICATION)]
    assert rows[1].target_refs == [ScriptureRef.parse("DAN 3:91", RUSSIAN_ORTHODOX_VERSIFICATION)]
    assert rows[1].source_segment == "DAN source chapter three, verse twenty four .".split()
    assert rows[1].target_segment == "DAN target chapter three, verse ninety one .".split()

    assert rows[2].source_refs == [ScriptureRef.parse("S3Y 1:1", ORIGINAL_VERSIFICATION)]
    assert rows[2].target_refs == [ScriptureRef.parse("DAN 3:24", RUSSIAN_ORTHODOX_VERSIFICATION)]
    assert rows[2].source_segment == "S3Y source chapter one, verse one .".split()
    assert rows[2].target_segment == "DAN target chapter three, verse twenty four .".split()

    assert rows[3].source_refs == [ScriptureRef.parse("S3Y 1:68", ORIGINAL_VERSIFICATION)]
    assert rows[3].target_refs == [ScriptureRef.parse("DAN 3:90", RUSSIAN_ORTHODOX_VERSIFICATION)]
    assert rows[3].source_segment == "S3Y source chapter one, verse sixty eight .".split()
    assert rows[3].target_segment == "DAN target chapter three, verse ninety .".split()


def test_to_pandas() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 .", TextRowFlags.NONE),
                text_row("text1", 2, "source segment 2 ."),
                text_row("text1", 3, "source segment 3 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2),
                text_row("text1", 3, "target segment 3 .", TextRowFlags.NONE),
            ],
        )
    )
    alignment_corpus = DictionaryAlignmentCorpus(
        MemoryAlignmentCollection(
            "text1",
            [
                alignment_row("text1", 1, AlignedWordPair(0, 0)),
                alignment_row("text1", 2),
                alignment_row("text1", 3, AlignedWordPair(2, 2)),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, alignment_corpus)
    df = parallel_corpus.to_pandas()

    assert len(df) == 3
    assert df.at[0, "text"] == "text1"
    assert df.at[0, "ref"] == 1
    assert df.at[0, "source"] == "source segment 1 ."
    assert df.at[0, "target"] == "target segment 1 ."
    assert set_equals(cast(List[Tuple[int, int]], df.at[0, "alignment"]), [(0, 0)])
    assert df.at[1, "text"] == "text1"
    assert df.at[1, "ref"] == 2
    assert df.at[1, "source"] == "source segment 2 ."
    assert df.at[1, "target"] == ""
    assert set_equals(cast(List[Tuple[int, int]], df.at[1, "alignment"]), [])
    assert df.at[2, "text"] == "text1"
    assert df.at[2, "ref"] == 3
    assert df.at[2, "source"] == "source segment 3 ."
    assert df.at[2, "target"] == "target segment 3 ."
    assert set_equals(cast(List[Tuple[int, int]], df.at[2, "alignment"]), [(2, 2)])


def test_from_pandas() -> None:
    df = pd.DataFrame(
        {
            "ref": [1, 2, 3],
            "source": ["source segment 1 .", "source segment 2 .", "source segment 3 ."],
            "target": ["target segment 1 .", "", "target segment 3 ."],
            "alignment": [[(0, 0)], [], [(2, 2)]],
        }
    )
    parallel_corpus = ParallelTextCorpus.from_pandas(df, default_text_id="text1")
    assert parallel_corpus.count() == 3
    assert parallel_corpus.count(include_empty=False) == 2
    rows = list(parallel_corpus)
    assert len(rows) == 3
    assert rows[0].text_id == "text1"
    assert rows[0].source_refs == [1]
    assert rows[0].target_refs == [1]
    assert rows[0].source_segment == ["source segment 1 ."]
    assert rows[0].target_segment == ["target segment 1 ."]
    assert rows[0].is_source_sentence_start
    assert rows[0].is_target_sentence_start
    assert set_equals(rows[0].aligned_word_pairs, [AlignedWordPair(0, 0)])
    assert rows[1].text_id == "text1"
    assert rows[1].source_refs == [2]
    assert rows[1].target_refs == [2]
    assert rows[1].source_segment == ["source segment 2 ."]
    assert rows[1].target_segment == []
    assert rows[1].is_source_sentence_start
    assert rows[1].is_target_sentence_start
    assert set_equals(rows[1].aligned_word_pairs, [])
    assert rows[2].text_id == "text1"
    assert rows[2].source_refs == [3]
    assert rows[2].target_refs == [3]
    assert rows[2].source_segment == ["source segment 3 ."]
    assert rows[2].target_segment == ["target segment 3 ."]
    assert rows[2].is_source_sentence_start
    assert rows[2].is_target_sentence_start
    assert set_equals(rows[2].aligned_word_pairs, [AlignedWordPair(2, 2)])


def test_to_hf_iterable_dataset() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 .", TextRowFlags.NONE),
                text_row("text1", 2, "source segment 2 ."),
                text_row("text1", 3, "source segment 3 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2),
                text_row("text1", 3, "target segment 3 .", TextRowFlags.NONE),
            ],
        )
    )
    alignment_corpus = DictionaryAlignmentCorpus(
        MemoryAlignmentCollection(
            "text1",
            [
                alignment_row("text1", 1, AlignedWordPair(0, 0)),
                alignment_row("text1", 2),
                alignment_row("text1", 3, AlignedWordPair(2, 2)),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, alignment_corpus)
    ds = parallel_corpus.to_hf_iterable_dataset("src", "trg")
    examples = list(ds)

    assert len(examples) == 3
    assert examples[0]["text"] == "text1"
    assert examples[0]["ref"] == ["1"]
    assert examples[0]["translation"]["src"] == "source segment 1 ."
    assert examples[0]["translation"]["trg"] == "target segment 1 ."
    assert examples[0]["alignment"]["src"] == [0]
    assert examples[0]["alignment"]["trg"] == [0]
    assert examples[1]["text"] == "text1"
    assert examples[1]["ref"] == ["2"]
    assert examples[1]["translation"]["src"] == "source segment 2 ."
    assert examples[1]["translation"]["trg"] == ""
    assert examples[1]["alignment"]["src"] == []
    assert examples[1]["alignment"]["trg"] == []
    assert examples[2]["text"] == "text1"
    assert examples[2]["ref"] == ["3"]
    assert examples[2]["translation"]["src"] == "source segment 3 ."
    assert examples[2]["translation"]["trg"] == "target segment 3 ."
    assert examples[2]["alignment"]["src"] == [2]
    assert examples[2]["alignment"]["trg"] == [2]


def test_from_hf_dataset() -> None:
    ds = Dataset.from_dict(
        {
            "text": ["text1", "text2", "text3"],
            "ref": [1, 2, 3],
            "translation": [
                {"src": "source segment 1 .", "trg": "target segment 1 ."},
                {"src": "source segment 2 .", "trg": ""},
                {"src": "source segment 3 .", "trg": "target segment 3 ."},
            ],
            "alignment": [{"src": [0], "trg": [0]}, {"src": [], "trg": []}, {"src": [2], "trg": [2]}],
        }
    )
    parallel_corpus = ParallelTextCorpus.from_hf_dataset(ds, "src", "trg")
    assert parallel_corpus.count() == 3
    assert parallel_corpus.count(include_empty=False) == 2
    rows = list(parallel_corpus)
    assert len(rows) == 3
    assert rows[0].text_id == "text1"
    assert rows[0].source_refs == [1]
    assert rows[0].target_refs == [1]
    assert rows[0].source_segment == ["source segment 1 ."]
    assert rows[0].target_segment == ["target segment 1 ."]
    assert rows[0].is_source_sentence_start
    assert rows[0].is_target_sentence_start
    assert set_equals(rows[0].aligned_word_pairs, [AlignedWordPair(0, 0)])
    assert rows[1].text_id == "text2"
    assert rows[1].source_refs == [2]
    assert rows[1].target_refs == [2]
    assert rows[1].source_segment == ["source segment 2 ."]
    assert rows[1].target_segment == []
    assert rows[1].is_source_sentence_start
    assert rows[1].is_target_sentence_start
    assert set_equals(rows[1].aligned_word_pairs, [])
    assert rows[2].text_id == "text3"
    assert rows[2].source_refs == [3]
    assert rows[2].target_refs == [3]
    assert rows[2].source_segment == ["source segment 3 ."]
    assert rows[2].target_segment == ["target segment 3 ."]
    assert rows[2].is_source_sentence_start
    assert rows[2].is_target_sentence_start
    assert set_equals(rows[2].aligned_word_pairs, [AlignedWordPair(2, 2)])


def test_count_no_rows() -> None:
    source_corpus = DictionaryTextCorpus()
    target_corpus = DictionaryTextCorpus()
    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus)

    assert parallel_corpus.count(include_empty=True) == 0
    assert parallel_corpus.count(include_empty=False) == 0


def test_count_missing_row() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row("text1", 3, "source segment 3 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2, "target segment 2 ."),
                text_row("text1", 3, "target segment 3 ."),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus)

    assert parallel_corpus.count(include_empty=True) == 2
    assert parallel_corpus.count(include_empty=False) == 2

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus, all_target_rows=True)

    assert parallel_corpus.count(include_empty=True) == 3
    assert parallel_corpus.count(include_empty=False) == 2


def test_count_empty_row() -> None:
    source_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "source segment 1 ."),
                text_row("text1", 2, "source segment 2 ."),
                text_row("text1", 3, "source segment 3 ."),
            ],
        )
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText(
            "text1",
            [
                text_row("text1", 1, "target segment 1 ."),
                text_row("text1", 2),
                text_row("text1", 3, "target segment 3 ."),
            ],
        )
    )

    parallel_corpus = StandardParallelTextCorpus(source_corpus, target_corpus)

    assert parallel_corpus.count(include_empty=True) == 3
    assert parallel_corpus.count(include_empty=False) == 2


def text_row(text_id: str, ref: Any, text: str = "", flags: TextRowFlags = TextRowFlags.SENTENCE_START) -> TextRow:
    return TextRow(text_id, ref, [] if len(text) == 0 else text.split(), flags)


def alignment_row(text_id: str, ref: int, *pairs: AlignedWordPair) -> AlignmentRow:
    return AlignmentRow(text_id, ref, list(pairs))


def set_equals(x: Optional[Iterable], y: Optional[Iterable]) -> bool:
    if x is None:
        return y is None
    if y is None:
        return False
    return set(x) == set(y)
