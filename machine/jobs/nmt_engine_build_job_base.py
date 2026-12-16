from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Callable, Generator, Iterable, Optional, Sequence, Tuple, cast

from ..corpora import flatten
from ..corpora.aligned_word_pair import AlignedWordPair
from ..corpora.corpora_utils import batch
from ..corpora.parallel_text_corpus import ParallelTextCorpus
from ..corpora.scripture_ref import ScriptureRef
from ..corpora.text_file_text_corpus import TextFileTextCorpus
from ..corpora.token_processors import lowercase
from ..tokenization.tokenizer_factory import create_tokenizer
from ..translation.transductive_word_alignment_model import TransductiveWordAlignmentModel
from ..translation.translation_engine import TranslationEngine
from ..translation.word_alignment_matrix import WordAlignmentMatrix
from ..utils.phased_progress_reporter import PhasedProgressReporter
from ..utils.progress_status import ProgressStatus
from .nmt_model_factory import NmtModelFactory
from .translation_engine_build_job import TranslationEngineBuildJob
from .translation_file_service import PretranslationInfo, TranslationFileService, _PostEditedPretranslationInfo
from .word_alignment_model_factory import WordAlignmentModelFactory

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..translation.llm.llm_completion_client import LlmUsageSummary
    from ..translation.llm.post_edit_segment import PostEditSegment


class NmtEngineBuildJobBase(TranslationEngineBuildJob, ABC):

    def __init__(
        self,
        config: Any,
        nmt_model_factory: NmtModelFactory,
        translation_file_service: TranslationFileService,
        word_alignment_model_factory: WordAlignmentModelFactory,
        post_edit_usage_reporter: Optional[Callable[[LlmUsageSummary], None]] = None,
    ) -> None:
        super().__init__(config, translation_file_service)
        self._nmt_model_factory = nmt_model_factory
        self._alignment_model_factory = word_alignment_model_factory
        self._post_edit_usage_reporter = post_edit_usage_reporter
        self.training_alignment_score: Optional[float] = None
        self._alignment_model_factory.init()

    def _batch_inference(
        self,
        parallel_training_corpus: ParallelTextCorpus,
        progress_reporter: PhasedProgressReporter,
        check_canceled: Optional[Callable[[], None]],
    ) -> None:
        self.training_alignment_score = None
        with self._translation_file_service.get_source_pretranslations() as src_pretranslations:
            inference_step_count = sum(1 for _ in src_pretranslations)
        with ExitStack() as stack:
            engine = stack.enter_context(self._nmt_model_factory.create_engine())
            src_pretranslations = stack.enter_context(self._translation_file_service.get_source_pretranslations())
            post_edit_model = self._config.get("post_edit_model")
            if post_edit_model:
                api_key = os.getenv("OPENROUTER_API_KEY")
                if not api_key:
                    raise RuntimeError("OPENROUTER_API_KEY is required for postediting.")
                temp_dir = stack.enter_context(TemporaryDirectory())
                drafts_path = Path(temp_dir) / "drafts.jsonl"
                with (
                    progress_reporter.start_next_phase() as phase_progress,
                    drafts_path.open("w", encoding="utf-8") as drafts_file,
                ):
                    for source, pt_info in self._translate(
                        engine, src_pretranslations, inference_step_count, phase_progress, check_canceled
                    ):
                        drafts_file.write(json.dumps([source, pt_info], ensure_ascii=False) + "\n")
                pretranslations = stack.enter_context(
                    closing(
                        self._post_edit(
                            drafts_path,
                            parallel_training_corpus,
                            post_edit_model,
                            api_key,
                            inference_step_count,
                            progress_reporter,
                            check_canceled,
                        )
                    )
                )
            else:
                phase_progress = stack.enter_context(progress_reporter.start_next_phase())
                pretranslations = self._translate(
                    engine, src_pretranslations, inference_step_count, phase_progress, check_canceled
                )
            if self._config.align_pretranslations:
                results: Iterable[PretranslationInfo] = self._align(
                    pretranslations, parallel_training_corpus, progress_reporter, check_canceled
                )
            else:
                results = (pt_info for _, pt_info in pretranslations)

            writer = stack.enter_context(self._translation_file_service.open_target_pretranslation_writer())
            for pt_info in results:
                writer.write(pt_info)

    def _post_edit(
        self,
        drafts_path: Path,
        parallel_training_corpus: ParallelTextCorpus,
        model: str,
        api_key: str,
        count: int,
        progress_reporter: PhasedProgressReporter,
        check_canceled: Optional[Callable[[], None]],
    ) -> Generator[Tuple[str, PretranslationInfo], None, None]:
        from ..translation.llm.example import Example
        from ..translation.llm.example_retriever_factory import ExampleRetrieverFactory
        from ..translation.llm.example_retriever_method import ExampleRetrievalMethod
        from ..translation.llm.llm_post_editor import LlmPostEditor
        from ..translation.llm.openrouter_llm_completion_client import OpenRouterLlmCompletionClient
        from ..translation.llm.post_edit_batch_error import PostEditBatchError

        examples = []
        with parallel_training_corpus.get_rows() as rows:
            for row in rows:
                if not row.is_empty:
                    examples.append(Example(row.source_text, row.target_text))
        retriever = ExampleRetrieverFactory.create_example_retriever(ExampleRetrievalMethod.TFIDF, examples)
        with (
            OpenRouterLlmCompletionClient(model=model, api_key=api_key, temperature=1.0) as client,
            progress_reporter.start_next_phase() as phase_progress,
            drafts_path.open("r", encoding="utf-8") as drafts_file,
        ):
            editor = LlmPostEditor(
                client,
                retriever,
                self._config.src_lang,
                self._config.trg_lang,
                source_language_name=self._config.src_lang_name,
                target_language_name=self._config.trg_lang_name,
            )
            completed = 0
            batch_size = self._config["post_edit_batch_size"]
            for draft_batch in batch(
                _with_verse_context(
                    _parse_pretranslations(json.loads(line) for line in drafts_file), batch_size, check_canceled
                ),
                batch_size,
            ):
                if check_canceled is not None:
                    check_canceled()
                segments = [segment for _, _, segment in draft_batch]

                def report_progress(status: ProgressStatus) -> None:
                    if check_canceled is not None:
                        check_canceled()
                    phase_progress(ProgressStatus.from_step(completed + status.step, count))

                try:
                    edited = editor.post_edit_batch(
                        segments,
                        max_workers=8,
                        consecutive=False,
                        progress=report_progress,
                    )
                except PostEditBatchError as error:
                    edited = error.results
                for (source, info, _), result in zip(draft_batch, edited, strict=True):
                    if not result.succeeded and source.strip():
                        logger.warning("Postediting failed for %s: %s", info["textId"], ", ".join(info["sourceRefs"]))
                    edited_info = cast(
                        _PostEditedPretranslationInfo,
                        {**info, "postEditedTranslation": result.translation if result.succeeded else ""},
                    )
                    yield source, edited_info
                completed += len(draft_batch)
            usage = client.usage_summary
            logger.info(
                "Postediting usage: %d prompt tokens, %d completion tokens, $%.6f",
                usage.input_token_count,
                usage.output_token_count,
                usage.reported_cost,
            )
            if self._post_edit_usage_reporter is not None:
                self._post_edit_usage_reporter(usage)

    def _align(
        self,
        pretranslations: Iterable[Tuple[str, PretranslationInfo]],
        parallel_training_corpus: ParallelTextCorpus,
        progress_reporter: PhasedProgressReporter,
        check_canceled: Optional[Callable[[], None]],
    ) -> Generator[PretranslationInfo, None, None]:
        if check_canceled is not None:
            check_canceled()

        tokenizer = create_tokenizer(self._config.thot_align.tokenizer)

        with TemporaryDirectory() as temp_dir:
            # Spool the translated pretranslations to disk so that the aligner can make multiple
            # passes over them without keeping the entire corpus in memory.
            logger.info("Aligning source to pretranslations")
            source_path = Path(temp_dir) / "pretranslations.src.txt"
            translation_path = Path(temp_dir) / "pretranslations.trg.txt"
            pretranslations_path = Path(temp_dir) / "pretranslations.json"
            with (
                source_path.open("w", encoding="utf-8", newline="\n") as source_file,
                translation_path.open("w", encoding="utf-8", newline="\n") as translation_file,
                pretranslations_path.open("w", encoding="utf-8", newline="\n") as pretranslations_file,
            ):
                for source_segment, pt_info in pretranslations:
                    source_file.write(" ".join(source_segment.split()) + "\n")
                    target_translation = pt_info.get("postEditedTranslation") or pt_info["translation"]
                    translation_file.write(" ".join(target_translation.split()) + "\n")
                    pretranslations_file.write(json.dumps(pt_info, ensure_ascii=False) + "\n")

            if check_canceled is not None:
                check_canceled()

            parallel_pretranslation_corpus = TextFileTextCorpus(source_path).align_rows(
                TextFileTextCorpus(translation_path)
            )

            # The pretranslations are placed at the beginning of the training corpus so that a
            # transductive model's training alignments can be matched back to them by index.
            alignment_parallel_corpus = flatten([parallel_pretranslation_corpus, parallel_training_corpus])

            logger.info("Training aligner")
            with (
                progress_reporter.start_next_phase() as phase_progress,
                self._alignment_model_factory.create_model_trainer(tokenizer, alignment_parallel_corpus) as trainer,
            ):
                trainer.train(progress=phase_progress, check_canceled=check_canceled)
                trainer.save()

            if check_canceled is not None:
                check_canceled()

            logger.info("Aligning pretranslations")
            batch_size: int = self._config["inference_batch_size"]
            with (
                self._alignment_model_factory.create_alignment_model() as alignment_model,
                parallel_pretranslation_corpus.tokenize(tokenizer).get_rows() as rows,
            ):
                transductive_model: Optional[TransductiveWordAlignmentModel] = None
                if isinstance(alignment_model, TransductiveWordAlignmentModel):
                    transductive_model = alignment_model
                index = 0
                for pt_batch in batch(zip(_read_pretranslations(pretranslations_path), rows, strict=True), batch_size):
                    if check_canceled is not None:
                        check_canceled()
                    # The aligner is trained on lowercased tokens, so it must also be given
                    # lowercased tokens when aligning and scoring; the original-cased tokens are
                    # written to the pretranslations.
                    segments = [(lowercase(row.source_segment), lowercase(row.target_segment)) for _, row in pt_batch]
                    if transductive_model is not None:
                        # The pretranslations are the first rows of the training corpus, so their
                        # alignments were already computed during training.
                        alignments: Sequence[WordAlignmentMatrix] = [
                            transductive_model.get_training_alignment(index + i) for i in range(len(pt_batch))
                        ]
                    else:
                        alignments = alignment_model.align_batch(segments)
                    for (pt_info, row), (source_segment, target_segment), alignment in zip(
                        pt_batch, segments, alignments, strict=True
                    ):
                        word_pairs = alignment.to_aligned_word_pairs(include_null=True)
                        alignment_model.compute_aligned_word_pair_scores(source_segment, target_segment, word_pairs)
                        pt_info["sourceTokens"] = list(row.source_segment)
                        pt_info["translationTokens"] = list(row.target_segment)
                        pt_info["alignment"] = AlignedWordPair.to_string(word_pairs, include_scores=True)
                        yield pt_info
                    index += len(pt_batch)

                score_total = 0.0
                score_count = 0
                with parallel_training_corpus.tokenize(tokenizer, force=True).get_rows() as training_rows:
                    for row_batch in batch(training_rows, batch_size):
                        if check_canceled is not None:
                            check_canceled()
                        segments = [(lowercase(row.source_segment), lowercase(row.target_segment)) for row in row_batch]
                        if transductive_model is not None:
                            alignments = [
                                transductive_model.get_training_alignment(index + offset)
                                for offset in range(len(row_batch))
                            ]
                        else:
                            alignments = alignment_model.align_batch(segments)
                        for row, (source_segment, target_segment), alignment in zip(
                            row_batch, segments, alignments, strict=True
                        ):
                            if row.is_empty:
                                continue
                            word_pairs = alignment.to_aligned_word_pairs(include_null=True)
                            if not word_pairs:
                                continue
                            alignment_model.compute_aligned_word_pair_scores(source_segment, target_segment, word_pairs)
                            score_total += sum(round(pair.translation_score, 8) for pair in word_pairs) / len(
                                word_pairs
                            )
                            score_count += 1
                        index += len(row_batch)
                if score_count:
                    self.training_alignment_score = score_total / score_count
                    logger.info("Average training alignment score: %.8f", self.training_alignment_score)

    @abstractmethod
    def _translate(
        self,
        engine: TranslationEngine,
        src_pretranslations: Iterable[PretranslationInfo],
        inference_step_count: int,
        phase_progress: Callable[[ProgressStatus], None],
        check_canceled: Optional[Callable[[], None]],
    ) -> Generator[Tuple[str, PretranslationInfo], None, None]: ...


def join_surrogate_pairs_if_needed(text: str) -> str:
    # Check if any characters are in the UTF-16 surrogate range, and join pairs and drop unpaired halves if needed.
    # These are not supported unjoined by UTF-8 encoding or the MBartTokenizer's Rust implementation.
    if any(0xD800 <= ord(char) <= 0xDFFF for char in text):
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "ignore")
    return text


def _read_pretranslations(path: Path) -> Generator[PretranslationInfo, None, None]:
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def _parse_pretranslations(
    pretranslations: Iterable[Tuple[str, PretranslationInfo]],
) -> Generator[Tuple[str, PretranslationInfo, Optional[ScriptureRef]], None, None]:
    for source_segment, pretranslation_info in pretranslations:
        try:
            refs = [ScriptureRef.parse(ref) for ref in pretranslation_info["sourceRefs"]]
        except (ValueError, IndexError):
            refs = []
        same_book = bool(refs) and all(ref.book_num == refs[0].book_num for ref in refs)
        if same_book and all(not ref.path and ref.verse_num > 0 for ref in refs):
            scripture_ref = refs[0]
        elif same_book:
            scripture_ref = next((ref for ref in refs if ref.path or ref.verse_num == 0), refs[0])
        else:
            scripture_ref = None
        yield source_segment, pretranslation_info, scripture_ref


def _are_consecutive_verses(previous: ScriptureRef, current: ScriptureRef) -> bool:
    if previous.book_num != current.book_num or previous.path or current.path:
        return False
    previous_verses = list(previous.verse_ref.all_verses())
    current_verses = list(current.verse_ref.all_verses())
    if not previous_verses or not current_verses:
        return False
    previous_verse = previous_verses[-1]
    current_verse = current_verses[0]
    if any(
        after.verse_num != before.verse_num + 1
        for verses in (previous_verses, current_verses)
        for before, after in zip(verses, verses[1:])
    ):
        return False
    if previous_verse.verse_num <= 0 or current_verse.verse_num <= 0:
        return False
    if previous_verse.segment() or current_verse.segment():
        return False
    if previous_verse.chapter_num == current_verse.chapter_num:
        return current_verse.verse_num == previous_verse.verse_num + 1
    return (
        current_verse.chapter_num == previous_verse.chapter_num + 1
        and previous_verse.verse_num
        == previous_verse.versification.get_last_verse(previous_verse.book_num, previous_verse.chapter_num)
        and current_verse.verse_num == 1
    )


def _are_consecutive_pretranslations(previous: PretranslationInfo, current: PretranslationInfo) -> bool:
    try:
        previous_refs = [ScriptureRef.parse(ref) for ref in previous["sourceRefs"]]
        current_refs = [ScriptureRef.parse(ref) for ref in current["sourceRefs"]]
    except (ValueError, IndexError):
        return False
    if not previous_refs or not current_refs:
        return False
    return all(
        _are_consecutive_verses(before, after)
        for refs in (previous_refs, current_refs)
        for before, after in zip(refs, refs[1:])
    ) and _are_consecutive_verses(previous_refs[-1], current_refs[0])


def _with_verse_context(
    pretranslations: Iterable[Tuple[str, PretranslationInfo, Optional[ScriptureRef]]],
    batch_size: int,
    check_canceled: Optional[Callable[[], None]] = None,
) -> Generator[Tuple[str, PretranslationInfo, PostEditSegment], None, None]:
    from ..translation.llm.context_verse import ContextVerse
    from ..translation.llm.post_edit_segment import PostEditSegment

    source = iter(pretranslations)
    pending: list[Tuple[str, PretranslationInfo, Optional[ScriptureRef]]] = []
    previous_key: Optional[Tuple[str, int]] = None
    previous_verses: list[Tuple[str, PretranslationInfo]] = []
    exhausted = False

    while not exhausted or pending:
        current = pending
        pending = []
        while len(current) < batch_size and not exhausted:
            pretranslation = next(source, None)
            if pretranslation is None:
                exhausted = True
            else:
                current.append(pretranslation)
        if not current:
            break

        _, last_info, last_ref = current[-1]
        last_key = (last_info["corpusId"], last_ref.book_num) if last_ref is not None else None
        following_pretranslations: list[Tuple[str, PretranslationInfo, Optional[ScriptureRef]]] = []
        if last_key is not None:
            following_verse_count = 0
            while following_verse_count < 2 and not exhausted:
                pretranslation = next(source, None)
                if pretranslation is None:
                    exhausted = True
                    break
                if check_canceled is not None:
                    check_canceled()
                _, info, scripture_ref = pretranslation
                key = (info["corpusId"], scripture_ref.book_num) if scripture_ref is not None else None
                if key != last_key:
                    pending.append(pretranslation)
                    break
                following_pretranslations.append(pretranslation)
                if scripture_ref is not None and not scripture_ref.path and scripture_ref.verse_num > 0:
                    following_verse_count += 1

        context_rows = current + following_pretranslations
        following_verses: list[int] = []
        next_key: Optional[Tuple[str, int]] = None
        contexts: list[list[ContextVerse]] = [[] for _ in current]
        for index in range(len(context_rows) - 1, -1, -1):
            _, info, scripture_ref = context_rows[index]
            key = (info["corpusId"], scripture_ref.book_num) if scripture_ref is not None else None
            if key != next_key:
                following_verses = []
            if index < len(current) and scripture_ref is not None:
                previous_info = info if not scripture_ref.path and scripture_ref.verse_num > 0 else None
                for offset, verse_index in enumerate(following_verses, start=1):
                    following_info = context_rows[verse_index][1]
                    if previous_info is not None and not _are_consecutive_pretranslations(
                        previous_info, following_info
                    ):
                        break
                    contexts[index].append(ContextVerse(offset, context_rows[verse_index][0]))
                    previous_info = following_info
            if scripture_ref is not None and not scripture_ref.path and scripture_ref.verse_num > 0:
                following_verses.insert(0, index)
                del following_verses[2:]
            next_key = key

        for index, (source_segment, info, scripture_ref) in enumerate(current):
            key = (info["corpusId"], scripture_ref.book_num) if scripture_ref is not None else None
            if key != previous_key:
                previous_verses = []
            if scripture_ref is not None:
                following_info = info if not scripture_ref.path and scripture_ref.verse_num > 0 else None
                preceding_context = []
                for previous_source, previous_info in reversed(previous_verses):
                    if following_info is not None and not _are_consecutive_pretranslations(
                        previous_info, following_info
                    ):
                        break
                    preceding_context.append(ContextVerse(-len(preceding_context) - 1, previous_source))
                    following_info = previous_info
                contexts[index][0:0] = reversed(preceding_context)
            yield source_segment, info, PostEditSegment(source_segment, info["translation"], tuple(contexts[index]))
            if scripture_ref is not None and not scripture_ref.path and scripture_ref.verse_num > 0:
                previous_verses.append((source_segment, info))
                del previous_verses[:-2]
            previous_key = key
            if check_canceled is not None:
                check_canceled()

        pending = following_pretranslations + pending
