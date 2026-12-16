import json
import os
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from typing import Callable, Generator, Iterator, List
from unittest.mock import call, patch

from decoy import Decoy, matchers
from pytest import approx, mark, raises
from testutils.mock_llm_completion_client import MockLlmCompletionClient
from testutils.mock_settings import MockSettings

from machine.annotations import Range
from machine.corpora import DictionaryTextCorpus, MemoryText, TextRow
from machine.jobs import (
    DictToJsonWriter,
    HuggingFaceNmtEngineBuildJob,
    NmtModelFactory,
    PretranslationInfo,
    TranslationFileService,
    WordAlignmentModelFactory,
)
from machine.jobs.nmt_engine_build_job_base import _parse_pretranslations, _with_verse_context
from machine.jobs.remote_llm_engine_build_job import RemoteLlmEngineBuildJob
from machine.jobs.remote_llm_model_factory import RemoteLlmModelFactory
from machine.translation import (
    Phrase,
    Trainer,
    TrainStats,
    TransductiveWordAlignmentModel,
    TranslationEngine,
    TranslationResult,
    TranslationSources,
    WordAlignmentMatrix,
    WordAlignmentModel,
)
from machine.translation.llm import (
    Completion,
    ContentBlockError,
    ExampleRetrievalMethod,
    LlmCompletionClient,
    LlmUsageSummary,
    RefusalError,
)
from machine.translation.llm.llm_post_editor import LlmPostEditor
from machine.utils import CanceledError, ContextManagedGenerator


@mark.parametrize(
    "corpus_size, align, post_edit, stages, percentages",
    [
        (1, False, False, ["train", "inference"], [0.9, 0.1]),
        (1, True, False, ["train", "inference", "align"], [0.8, 0.1, 0.1]),
        (1, False, True, ["train", "inference", "post_edit"], [0.8, 0.1, 0.1]),
        (1, True, True, ["train", "inference", "post_edit", "align"], [0.7, 0.1, 0.1, 0.1]),
        (0, False, False, ["inference"], [1.0]),
        (0, True, False, ["inference", "align"], [0.9, 0.1]),
        (0, False, True, ["inference", "post_edit"], [0.9, 0.1]),
        (0, True, True, ["inference", "post_edit", "align"], [0.8, 0.1, 0.1]),
    ],
)
def test_progress_phases(
    decoy: Decoy, corpus_size: int, align: bool, post_edit: bool, stages: List[str], percentages: List[float]
) -> None:
    env = _TestEnvironment(decoy)
    env.config.update({"align_pretranslations": align, "post_edit_model": "openai/example" if post_edit else None})

    phases = env.job._get_progress_reporter(None, corpus_size).phases

    assert [phase.stage for phase in phases] == stages
    assert [phase.percentage for phase in phases] == approx(percentages)
    assert sum(phase.percentage for phase in phases) == approx(1.0)


def test_run(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy, transductive=True)
    stages = []
    env.job.run(progress=lambda status: stages.append(getattr(status, "phase_stage", None)))

    pretranslations = json.loads(env.target_pretranslations)
    assert len(pretranslations) == 1
    assert pretranslations[0]["translation"] == "Please, I have booked a room."
    assert pretranslations[0]["sourceTokens"] == [
        "Por",
        "favor",
        ",",
        "tengo",
        "reservada",
        "una",
        "habitación",
        ".",
    ]
    assert pretranslations[0]["translationTokens"] == ["Please", ",", "I", "have", "booked", "a", "room", "."]
    assert len(pretranslations[0]["alignment"]) > 0
    assert pretranslations[0]["sequenceConfidence"] == 0.5
    assert stages.index("inference") < stages.index("align")
    decoy.verify(env.model.align_batch(matchers.Anything()), times=0)
    decoy.verify(env.translation_file_service.save_model(Path("model.tar.gz"), "models/save-model.tar.gz"), times=1)


def test_run_with_surrogate_pair(decoy: Decoy) -> None:
    env = _TestEnvironment(
        decoy,
        transductive=True,
        source_text="亚撒黑仍不肯转开。故此，押尼珥就用枪\ud863\udc54刺入他的肚腹，甚至枪从背后透出，亚撒黑就在那里仆倒而死。众人赶到亚撒黑仆倒而死的地方，就都站住。",
    )
    env.job.run()

    pretranslations = json.loads(env.target_pretranslations)
    assert len(pretranslations) == 1
    assert pretranslations[0]["translation"] == "Please, I have booked a room."
    assert pretranslations[0]["sourceTokens"] == [
        "亚撒黑仍不肯转开",
        "。",
        "故此",
        "，",
        "押尼珥就用枪𨱔刺入他的肚腹",
        "，",
        "甚至枪从背后透出",
        "，",
        "亚撒黑就在那里仆倒而死",
        "。",
        "众人赶到亚撒黑仆倒而死的地方",
        "，",
        "就都站住",
        "。",
    ]
    assert pretranslations[0]["translationTokens"] == ["Please", ",", "I", "have", "booked", "a", "room", "."]
    assert len(pretranslations[0]["alignment"]) > 0
    assert pretranslations[0]["sequenceConfidence"] == 0.5
    decoy.verify(env.model.align_batch(matchers.Anything()), times=0)
    decoy.verify(env.translation_file_service.save_model(Path("model.tar.gz"), "models/save-model.tar.gz"), times=1)


def test_run_with_lone_surrogate(decoy: Decoy) -> None:
    env = _TestEnvironment(
        decoy,
        transductive=True,
        source_text="lone\ud863surrogate",
    )
    env.job.run()

    pretranslations = json.loads(env.target_pretranslations)
    assert len(pretranslations) == 1
    assert pretranslations[0]["sourceTokens"] == ["lonesurrogate"]


def test_run_inductive_fallback(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy, transductive=False)
    env.job.run()

    pretranslations = json.loads(env.target_pretranslations)
    assert len(pretranslations) == 1
    assert pretranslations[0]["sourceTokens"] == [
        "Por",
        "favor",
        ",",
        "tengo",
        "reservada",
        "una",
        "habitación",
        ".",
    ]
    assert pretranslations[0]["translationTokens"] == ["Please", ",", "I", "have", "booked", "a", "room", "."]
    assert len(pretranslations[0]["alignment"]) > 0


def test_alignment_inputs_keep_embedded_whitespace_in_one_row(decoy: Decoy) -> None:
    env = _TestEnvironment(
        decoy,
        transductive=False,
        source_text="Por favor,\ntengo reservada una habitación.",
        draft="Please,\tI have booked\na room.",
    )

    env.job.run()

    pretranslation = json.loads(env.target_pretranslations)[0]
    assert pretranslation["translation"] == "Please,\tI have booked\na room."
    assert pretranslation["translationTokens"] == ["Please", ",", "I", "have", "booked", "a", "room", "."]
    assert len(pretranslation["alignment"]) > 0
    assert env.align_batch_sizes == [1]


def test_run_batched_transductive(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy, transductive=True, num_pretranslations=3, batch_size=2)
    env.job.run()

    pretranslations = json.loads(env.target_pretranslations)
    assert len(pretranslations) == 3
    assert [pt["textId"] for pt in pretranslations] == ["text1", "text2", "text3"]
    for pretranslation in pretranslations:
        assert pretranslation["translation"] == "Please, I have booked a room."
        assert len(pretranslation["alignment"]) > 0
    assert env.translate_batch_sizes == [2, 1]
    assert env.training_alignment_requests == [0, 1, 2]


def test_run_batched_inductive(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy, transductive=False, num_pretranslations=3, batch_size=2)
    env.job.run()

    pretranslations = json.loads(env.target_pretranslations)
    assert len(pretranslations) == 3
    for pretranslation in pretranslations:
        assert len(pretranslation["alignment"]) > 0
    assert env.align_batch_sizes == [2, 1]


def test_training_alignment_score_transductive(decoy: Decoy) -> None:
    env, matrices, seen_segments = _training_alignment_score_environment(decoy, transductive=True)

    def training_alignment(index: int) -> WordAlignmentMatrix:
        env.training_alignment_requests.append(index)
        return matrices[0 if index < 2 else index - 1]

    with patch.object(env.model, "get_training_alignment", side_effect=training_alignment):
        env.job.run()

    assert env.job.training_alignment_score == approx(((0.80000000 + 0.20000001) / 2 + 0.6) / 2, abs=1e-12, rel=0)
    assert seen_segments[-2:] == [(["uno"], ["one", "two"]), (["dos", "tres", "cuatro"], ["three"])]
    assert env.training_alignment_requests == [0, 1, 2, 3]


def test_training_alignment_score_inductive(decoy: Decoy) -> None:
    env, matrices, seen_segments = _training_alignment_score_environment(decoy, transductive=False)

    def align_batch(segments):
        env.align_batch_sizes.append(len(segments))
        return [
            matrices[1] if source == ["uno"] else matrices[2] if source == ["dos", "tres", "cuatro"] else matrices[0]
            for source, _ in segments
        ]

    with patch.object(env.model, "align_batch", side_effect=align_batch):
        env.job.run()

    assert env.job.training_alignment_score == approx(((0.80000000 + 0.20000001) / 2 + 0.6) / 2, abs=1e-12, rel=0)
    assert seen_segments[-2:] == [(["uno"], ["one", "two"]), (["dos", "tres", "cuatro"], ["three"])]
    assert env.align_batch_sizes == [1, 1, 1, 1]


def _training_alignment_score_environment(decoy: Decoy, transductive: bool):
    env = _TestEnvironment(decoy, transductive=transductive, num_pretranslations=2, batch_size=1)
    source_corpus = DictionaryTextCorpus(
        MemoryText("text", [TextRow("text", 1, ["Uno"]), TextRow("text", 2, ["Dos Tres Cuatro"])])
    )
    target_corpus = DictionaryTextCorpus(
        MemoryText("text", [TextRow("text", 1, ["One Two"]), TextRow("text", 2, ["Three"])])
    )
    decoy.when(env.translation_file_service.create_source_corpus()).then_return(source_corpus)
    decoy.when(env.translation_file_service.create_target_corpus()).then_return(target_corpus)
    matrices = [
        WordAlignmentMatrix.from_word_pairs(8, 8, [(index, index) for index in range(8)]),
        WordAlignmentMatrix.from_word_pairs(1, 2, [(0, 0)]),
        WordAlignmentMatrix.from_word_pairs(3, 1, [(0, 0)]),
    ]
    seen_segments = []

    def score_pairs(source_segment, target_segment, word_pairs) -> None:
        seen_segments.append((source_segment, target_segment))
        for pair in word_pairs:
            if source_segment == ["uno"]:
                pair.translation_score = 0.800000001 if pair.source_index < 0 else 0.200000009
            elif source_segment == ["dos", "tres", "cuatro"]:
                pair.translation_score = 0.6
            else:
                pair.translation_score = 0.4

    decoy.when(
        env.model.compute_aligned_word_pair_scores(matchers.Anything(), matchers.Anything(), matchers.Anything())
    ).then_do(score_pairs)
    return env, matrices, seen_segments


def test_training_alignment_score_absent_without_training_rows(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy, transductive=True)
    env.job.run()
    assert env.job.training_alignment_score is None


def test_training_alignment_score_skips_empty_rows(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy, transductive=True, num_pretranslations=0, batch_size=2)
    decoy.when(env.translation_file_service.create_source_corpus()).then_return(
        DictionaryTextCorpus(
            MemoryText(
                "text",
                [
                    TextRow("text", 1, ["Uno"]),
                    TextRow("text", 2, ["Dos"]),
                    TextRow("text", 3, []),
                    TextRow("text", 4, ["Cuatro"]),
                ],
            )
        )
    )
    decoy.when(env.translation_file_service.create_target_corpus()).then_return(
        DictionaryTextCorpus(
            MemoryText(
                "text",
                [
                    TextRow("text", 1, ["One"]),
                    TextRow("text", 2, []),
                    TextRow("text", 3, ["Three"]),
                    TextRow("text", 4, ["Four"]),
                ],
            )
        )
    )
    matrices = [
        WordAlignmentMatrix.from_word_pairs(1, 1, [(0, 0)]),
        WordAlignmentMatrix.from_word_pairs(1, 0, []),
        WordAlignmentMatrix.from_word_pairs(0, 1, []),
        WordAlignmentMatrix.from_word_pairs(1, 1, [(0, 0)]),
    ]

    def score_pairs(source_segment, target_segment, word_pairs) -> None:
        for pair in word_pairs:
            pair.translation_score = 0.9 if source_segment and target_segment else 0.1

    decoy.when(
        env.model.compute_aligned_word_pair_scores(matchers.Anything(), matchers.Anything(), matchers.Anything())
    ).then_do(score_pairs)
    with patch.object(env.model, "get_training_alignment", side_effect=matrices) as get_alignment:
        env.job.run()

    assert env.job.training_alignment_score == approx(0.9)
    assert get_alignment.call_args_list == [call(0), call(1), call(2), call(3)]


def test_cancel(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy)
    checker = _CancellationChecker(3)
    with raises(CanceledError):
        env.job.run(check_canceled=checker.check_canceled)

    assert env.target_pretranslations == ""


def test_post_edit_before_alignment(decoy: Decoy) -> None:
    post_edit_usage: List[LlmUsageSummary] = []
    env = _TestEnvironment(decoy, transductive=False, post_edit_usage_reporter=post_edit_usage.append)
    env.config.update({"post_edit_model": "openai/example"})
    decoy.when(env.translation_file_service.create_source_corpus()).then_return(
        DictionaryTextCorpus(MemoryText("text", [TextRow("text", 1, ["Por", "favor"])]))
    )
    decoy.when(env.translation_file_service.create_target_corpus()).then_return(
        DictionaryTextCorpus(MemoryText("text", [TextRow("text", 1, ["Please"])]))
    )
    client = MockLlmCompletionClient(
        [Completion('{"translation":"Please, I booked a room."}', 0.25, input_token_count=12, output_token_count=3)]
    )
    stages = []
    with (
        patch.dict(os.environ, {"OPENROUTER_API_KEY": "test"}),
        patch(
            "machine.translation.llm.openrouter_llm_completion_client.OpenRouterLlmCompletionClient",
            return_value=client,
        ) as factory,
    ):
        env.job.run(progress=lambda status: stages.append(getattr(status, "phase_stage", None)))

    result = json.loads(env.target_pretranslations)[0]
    assert result["translation"] == "Please, I have booked a room."
    assert result["postEditedTranslation"] == "Please, I booked a room."
    assert result["translationTokens"] == ["Please", ",", "I", "booked", "a", "room", "."]
    assert result["sequenceConfidence"] == 0.5
    assert result["sourceRefs"] == ["ref1"]
    assert "Please</target>" in client.requests[0]["messages"][1]["content"]
    assert stages.index("inference") < stages.index("post_edit") < stages.index("align")
    assert post_edit_usage == [LlmUsageSummary(1, 12, 3, 0.25, 0)]
    factory.assert_called_once_with(model="openai/example", api_key="test", temperature=1.0)


def test_post_edit_verse_context_skips_non_verses_and_resets_at_boundaries() -> None:
    refs = [
        ("corpus1", "GEN 1:1"),
        ("corpus1", "GEN 1:1/1:s"),
        ("corpus1", "GEN 1:2"),
        ("corpus1", "GEN 1:3"),
        ("corpus1", "GEN 1:31"),
        ("corpus1", "GEN 2:1"),
        ("corpus2", "GEN 1:31"),
        ("corpus2", "EXO 1:32"),
    ]
    drafts = [
        (
            f"source {index}",
            PretranslationInfo(
                corpusId=corpus,
                textId="text",
                sourceRefs=[ref],
                targetRefs=[ref],
                translation=f"draft {index}",
                sourceTokens=[],
                translationTokens=[],
                alignment="",
                sequenceConfidence=0,
            ),
        )
        for index, (corpus, ref) in enumerate(refs)
    ]

    segments = [segment for _, _, segment in _with_verse_context(_parse_pretranslations(drafts), 3)]
    assert len(segments) == len(drafts)

    assert [(verse.offset_from_segment, verse.source) for verse in segments[2].context_verses] == [
        (-1, "source 0"),
        (1, "source 3"),
    ]
    assert [(verse.offset_from_segment, verse.source) for verse in segments[4].context_verses] == [
        (1, "source 5"),
    ]
    assert [(verse.offset_from_segment, verse.source) for verse in segments[5].context_verses] == [
        (-1, "source 4"),
    ]
    assert segments[6].context_verses == ()
    assert segments[7].context_verses == ()


def test_post_edit_prompt_includes_verse_context(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy, num_pretranslations=67, source_texts=[f"source {i}" for i in range(67)])
    env.config.update(
        {
            "post_edit_model": "openai/example",
            "align_pretranslations": False,
            "inference_batch_size": 64,
            "post_edit_batch_size": 16,
        }
    )
    with env.translation_file_service.get_source_pretranslations() as rows:
        original_pretranslations = list(rows)

    def pretranslations() -> Generator[PretranslationInfo, None, None]:
        for index, row in enumerate(original_pretranslations):
            item = row.copy()
            item["sourceRefs"] = [f"GEN 1:{index + 1}"]
            yield item

    decoy.when(env.translation_file_service.get_source_pretranslations()).then_do(
        lambda: ContextManagedGenerator(pretranslations())
    )
    client = MockLlmCompletionClient([Completion('{"translation":"edited"}') for _ in range(67)])
    post_edit_batch_sizes = []
    original_post_edit_batch = LlmPostEditor.post_edit_batch

    def record_post_edit_batch(self, segments, **kwargs):
        post_edit_batch_sizes.append(len(segments))
        return original_post_edit_batch(self, segments, **kwargs)

    with (
        patch.dict(os.environ, {"OPENROUTER_API_KEY": "test"}),
        patch.object(LlmPostEditor, "post_edit_batch", record_post_edit_batch),
        patch(
            "machine.translation.llm.openrouter_llm_completion_client.OpenRouterLlmCompletionClient",
            return_value=client,
        ),
    ):
        env.job.run()

    prompts = {
        request["messages"][1]["content"].rsplit("\n", 1)[-1]: request["messages"][1]["content"]
        for request in client.requests
    }
    prompt = prompts["source 63"]
    assert (
        '<verse offset="-2">\n    <source lang="es">source 61</source>\n'
        '    <target lang="en" status="not_available"/>\n  </verse>'
    ) in prompt
    assert (
        '<verse offset="2">\n    <source lang="es">source 65</source>\n'
        '    <target lang="en" status="not_available"/>\n  </verse>'
    ) in prompt
    passage_context = prompt.split("<passage_context>")[1].split("</passage_context>")[0]
    assert passage_context.count('<target lang="en" status="not_available"/>') == 4
    assert "Please, I have booked a room." not in passage_context
    assert post_edit_batch_sizes == [16, 16, 16, 16, 3]


def test_unchanged_post_edit_is_written(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy)
    env.config.update({"post_edit_model": "openai/example", "align_pretranslations": False})
    client = MockLlmCompletionClient([Completion('{"translation":"Please, I have booked a room."}')])
    with (
        patch.dict(os.environ, {"OPENROUTER_API_KEY": "test"}),
        patch(
            "machine.translation.llm.openrouter_llm_completion_client.OpenRouterLlmCompletionClient",
            return_value=client,
        ),
    ):
        env.job.run()

    result = json.loads(env.target_pretranslations)[0]
    assert result["translation"] == "Please, I have booked a room."
    assert result["postEditedTranslation"] == result["translation"]
    assert result["sequenceConfidence"] == 0.5


def test_empty_source_has_blank_post_edit(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy, source_text="")
    env.config.update({"post_edit_model": "openai/example", "align_pretranslations": False})
    client = MockLlmCompletionClient([])
    with (
        patch.dict(os.environ, {"OPENROUTER_API_KEY": "test"}),
        patch(
            "machine.translation.llm.openrouter_llm_completion_client.OpenRouterLlmCompletionClient",
            return_value=client,
        ),
    ):
        env.job.run()

    result = json.loads(env.target_pretranslations)[0]
    assert result["translation"] == "Please, I have booked a room."
    assert result["postEditedTranslation"] == ""
    assert client.requests == []


def test_refused_post_edit_aligns_raw_draft(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy, transductive=False)
    env.config.update({"post_edit_model": "openai/example"})
    client = MockLlmCompletionClient([RefusalError([], "refused")])
    with (
        patch.dict(os.environ, {"OPENROUTER_API_KEY": "test"}),
        patch(
            "machine.translation.llm.openrouter_llm_completion_client.OpenRouterLlmCompletionClient",
            return_value=client,
        ),
    ):
        env.job.run()

    result = json.loads(env.target_pretranslations)[0]
    assert result["translation"] == "Please, I have booked a room."
    assert result["postEditedTranslation"] == ""
    assert result["translationTokens"] == ["Please", ",", "I", "have", "booked", "a", "room", "."]
    assert result["alignment"]
    assert result["sequenceConfidence"] == 0.5


def test_failed_post_edit_preserves_other_results(decoy: Decoy, caplog) -> None:
    env = _TestEnvironment(decoy, num_pretranslations=3, source_texts=["source one", "source two", "source three"])
    env.config.update({"post_edit_model": "openai/example", "align_pretranslations": False})

    class SourceAwareClient(LlmCompletionClient):
        def complete(self, messages, logprobs=False, response_schema=None):
            source = messages[-1]["content"].rsplit("\n", 1)[-1]
            if source == "source two":
                raise ConnectionError("429 Too Many Requests")
            translation = {"source one": "Edited one.", "source three": "Edited three."}[source]
            return Completion(json.dumps({"translation": translation}))

    client = SourceAwareClient()
    with (
        patch.dict(os.environ, {"OPENROUTER_API_KEY": "test"}),
        patch(
            "machine.translation.llm.openrouter_llm_completion_client.OpenRouterLlmCompletionClient",
            return_value=client,
        ),
    ):
        env.job.run()

    results = json.loads(env.target_pretranslations)
    assert [result["textId"] for result in results] == ["text1", "text2", "text3"]
    assert all(result["translation"] == "Please, I have booked a room." for result in results)
    assert [result["postEditedTranslation"] for result in results] == ["Edited one.", "", "Edited three."]
    assert all(result["sequenceConfidence"] == 0.5 for result in results)
    assert "429 Too Many Requests" in caplog.text
    assert "Postediting failed for text2: ref2" in caplog.text


def test_post_edit_refusal_preserves_draft_whitespace(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy, draft=" draft  ")
    env.config.update({"post_edit_model": "openai/example", "align_pretranslations": False})
    client = MockLlmCompletionClient([RefusalError([], "refused")])
    with (
        patch.dict(os.environ, {"OPENROUTER_API_KEY": "test"}),
        patch(
            "machine.translation.llm.openrouter_llm_completion_client.OpenRouterLlmCompletionClient",
            return_value=client,
        ),
    ):
        env.job.run()

    result = json.loads(env.target_pretranslations)[0]
    assert result["translation"] == " draft  "
    assert result["postEditedTranslation"] == ""


def test_post_edit_requires_api_key(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy)
    env.config.update({"post_edit_model": "openai/example"})
    with patch.dict(os.environ, {}, clear=True), raises(RuntimeError, match="OPENROUTER_API_KEY"):
        env.job.run()


def test_post_edit_cancellation(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy)
    env.config.update({"post_edit_model": "openai/example"})
    client = MockLlmCompletionClient([Completion('{"translation":"Changed."}')])

    def progress(status) -> None:
        if status.phase_stage == "post_edit" and status.phase_step == 1:
            raise CanceledError()

    with (
        patch.dict(os.environ, {"OPENROUTER_API_KEY": "test"}),
        patch(
            "machine.translation.llm.openrouter_llm_completion_client.OpenRouterLlmCompletionClient",
            return_value=client,
        ),
        raises(CanceledError),
    ):
        env.job.run(progress=progress)


def test_remote_build_post_edits_drafts(decoy: Decoy, caplog) -> None:
    env = _TestEnvironment(decoy, transductive=False)
    env.config.update(
        {
            "post_edit_model": "openai/editor",
            "align_pretranslations": False,
            "remote_llm": {"num_examples": 0, "batch_size": 1, "num_workers": 1},
        }
    )
    drafting_client = MockLlmCompletionClient(
        [
            ContentBlockError([], "blocked", cost=0.2, input_token_count=100, output_token_count=5),
            Completion("A draft.", 0.1, input_token_count=50, output_token_count=3),
        ]
    )
    postediting_client = MockLlmCompletionClient([Completion('{"translation":"An edited draft."}', 0.5)])
    job = RemoteLlmEngineBuildJob(
        env.config,
        RemoteLlmModelFactory(env.config, drafting_client, ExampleRetrievalMethod.TFIDF),
        env.translation_file_service,
        env.word_alignment_model_factory,
        drafting_client,
    )
    with (
        patch.dict(os.environ, {"OPENROUTER_API_KEY": "test"}),
        patch(
            "machine.translation.llm.openrouter_llm_completion_client.OpenRouterLlmCompletionClient",
            return_value=postediting_client,
        ),
        patch("machine.translation.llm.remote_llm_engine.sleep"),
        caplog.at_level("INFO"),
    ):
        job.run()

    result = json.loads(env.target_pretranslations)[0]
    assert result["translation"] == "A draft."
    assert result["postEditedTranslation"] == "An edited draft."
    assert "A draft." in postediting_client.requests[0]["messages"][1]["content"]
    assert "Remote LLM usage: 2 requests, 150 prompt tokens, 8 completion tokens, $0.300000" in caplog.text
    assert postediting_client.total_cost == 0.5


def test_post_edit_empty_pretranslations(decoy: Decoy) -> None:
    env = _TestEnvironment(decoy, num_pretranslations=0)
    env.config.update({"post_edit_model": "openai/example", "align_pretranslations": False})
    client = MockLlmCompletionClient([])
    with (
        patch.dict(os.environ, {"OPENROUTER_API_KEY": "test"}),
        patch(
            "machine.translation.llm.openrouter_llm_completion_client.OpenRouterLlmCompletionClient",
            return_value=client,
        ),
    ):
        env.job.run()

    assert json.loads(env.target_pretranslations) == []
    assert client.requests == []


class _TransductiveModel(WordAlignmentModel, TransductiveWordAlignmentModel):
    pass


def _create_translation_result(translation: str = "Please, I have booked a room.") -> TranslationResult:
    return TranslationResult(
        translation=translation,
        source_tokens="Por favor , tengo reservada una habitación .".split(),
        target_tokens="Please , I have booked a room .".split(),
        confidences=[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        sequence_confidence=0.5,
        sources=[TranslationSources.NMT] * 8,
        alignment=WordAlignmentMatrix.from_word_pairs(
            8, 8, {(0, 0), (1, 0), (2, 1), (3, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7)}
        ),
        phrases=[Phrase(Range.create(0, 8), 8)],
    )


class _TestEnvironment:
    def __init__(
        self,
        decoy: Decoy,
        transductive: bool = False,
        num_pretranslations: int = 1,
        batch_size: int = 100,
        source_text: str = "Por favor, tengo reservada una habitación.",
        draft: str = "Please, I have booked a room.",
        source_texts: List[str] | None = None,
        post_edit_usage_reporter: Callable[[LlmUsageSummary], None] | None = None,
    ) -> None:
        self.source_tokenizer_trainer = decoy.mock(cls=Trainer)
        self.target_tokenizer_trainer = decoy.mock(cls=Trainer)
        decoy.when(self.source_tokenizer_trainer.__enter__()).then_return(self.source_tokenizer_trainer)
        decoy.when(self.target_tokenizer_trainer.__enter__()).then_return(self.target_tokenizer_trainer)

        self.model_trainer = decoy.mock(cls=Trainer)
        decoy.when(self.model_trainer.__enter__()).then_return(self.model_trainer)
        stats = TrainStats()
        stats.train_corpus_size = 3
        stats.metrics["bleu"] = 30.0
        decoy.when(self.model_trainer.stats).then_return(stats)

        self.translate_batch_sizes: List[int] = []

        def _translate_batch(segments: List[str]) -> List[TranslationResult]:
            self.translate_batch_sizes.append(len(segments))
            return [_create_translation_result(draft) for _ in segments]

        self.engine = decoy.mock(cls=TranslationEngine)
        decoy.when(self.engine.__enter__()).then_return(self.engine)
        decoy.when(self.engine.translate_batch(matchers.Anything())).then_do(_translate_batch)

        self.nmt_model_factory = decoy.mock(cls=NmtModelFactory)
        decoy.when(self.nmt_model_factory.train_tokenizer).then_return(True)
        decoy.when(self.nmt_model_factory.create_source_tokenizer_trainer(matchers.Anything())).then_return(
            self.source_tokenizer_trainer
        )
        decoy.when(self.nmt_model_factory.create_target_tokenizer_trainer(matchers.Anything())).then_return(
            self.target_tokenizer_trainer
        )
        decoy.when(self.nmt_model_factory.create_model_trainer(matchers.Anything())).then_return(self.model_trainer)
        decoy.when(self.nmt_model_factory.create_engine()).then_return(self.engine)
        decoy.when(self.nmt_model_factory.save_model()).then_return(Path("model.tar.gz"))

        self.translation_file_service = decoy.mock(cls=TranslationFileService)
        decoy.when(self.translation_file_service.create_source_corpus()).then_return(DictionaryTextCorpus())
        decoy.when(self.translation_file_service.create_target_corpus()).then_return(DictionaryTextCorpus())
        decoy.when(self.translation_file_service.exists_source_corpus()).then_return(True)
        decoy.when(self.translation_file_service.exists_target_corpus()).then_return(True)

        decoy.when(self.translation_file_service.get_source_pretranslations()).then_do(
            lambda: ContextManagedGenerator(
                (
                    pi
                    for pi in [
                        PretranslationInfo(
                            corpusId="corpus1",
                            textId=f"text{i + 1}",
                            sourceRefs=[f"ref{i + 1}"],
                            targetRefs=[f"ref{i + 1}"],
                            translation=source_texts[i] if source_texts is not None else source_text,
                            sourceTokens=[],
                            translationTokens=[],
                            alignment="",
                            sequenceConfidence=0.5,
                        )
                        for i in range(num_pretranslations)
                    ]
                )
            )
        )

        self.target_pretranslations = ""

        @contextmanager
        def open_target_pretranslation_writer(env: _TestEnvironment) -> Iterator[DictToJsonWriter]:
            file = StringIO()
            file.write("[\n")
            yield DictToJsonWriter(file)
            file.write("\n]\n")
            env.target_pretranslations = file.getvalue()

        decoy.when(self.translation_file_service.open_target_pretranslation_writer()).then_do(
            lambda: open_target_pretranslation_writer(self)
        )

        self.alignment_model_trainer = decoy.mock(cls=Trainer)
        decoy.when(self.alignment_model_trainer.__enter__()).then_return(self.alignment_model_trainer)
        stats = TrainStats()
        decoy.when(self.alignment_model_trainer.stats).then_return(stats)

        alignment = WordAlignmentMatrix.from_word_pairs(
            row_count=8,
            column_count=8,
            set_values=[(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7)],
        )
        self.training_alignment_requests: List[int] = []
        self.align_batch_sizes: List[int] = []

        def _get_training_alignment(n: int) -> WordAlignmentMatrix:
            self.training_alignment_requests.append(n)
            return alignment

        def _align_batch(segments: List[object]) -> List[WordAlignmentMatrix]:
            self.align_batch_sizes.append(len(segments))
            return [alignment for _ in segments]

        if transductive:
            self.model = decoy.mock(cls=_TransductiveModel)
            decoy.when(self.model.__enter__()).then_return(self.model)
            decoy.when(self.model.get_training_alignment(matchers.Anything())).then_do(_get_training_alignment)
        else:
            self.model = decoy.mock(cls=WordAlignmentModel)
            decoy.when(self.model.__enter__()).then_return(self.model)
            decoy.when(self.model.align_batch(matchers.Anything())).then_do(_align_batch)

        self.word_alignment_model_factory = decoy.mock(cls=WordAlignmentModelFactory)
        decoy.when(
            self.word_alignment_model_factory.create_model_trainer(matchers.Anything(), matchers.Anything())
        ).then_return(self.alignment_model_trainer)
        decoy.when(self.word_alignment_model_factory.create_alignment_model()).then_return(self.model)
        decoy.when(self.word_alignment_model_factory.save_model()).then_return(Path("model.zip"))

        self.config = MockSettings(
            {
                "src_lang": "es",
                "trg_lang": "en",
                "src_lang_name": None,
                "trg_lang_name": None,
                "save_model": "save-model",
                "inference_batch_size": batch_size,
                "post_edit_batch_size": 64,
                "align_pretranslations": True,
                "build_id": "my_build",
                "thot_align": {
                    "tokenizer": "latin",
                    "model_type": "eflomal",
                    "word_alignment_heuristic": "grow-diag-final-and",
                },
                "data_dir": "~/machine",
                "shared_file_folder": "dev",
            }
        )
        self.job = HuggingFaceNmtEngineBuildJob(
            self.config,
            self.nmt_model_factory,
            self.translation_file_service,
            self.word_alignment_model_factory,
            post_edit_usage_reporter,
        )


class _CancellationChecker:
    def __init__(self, raise_count: int) -> None:
        self._call_count = 0
        self._raise_count = raise_count

    def check_canceled(self) -> None:
        self._call_count += 1
        if self._call_count == self._raise_count:
            raise CanceledError
