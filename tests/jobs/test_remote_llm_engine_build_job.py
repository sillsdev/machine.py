from types import SimpleNamespace
from unittest.mock import MagicMock

from machine.corpora.parallel_text_corpus import ParallelTextCorpus
from machine.corpora.parallel_text_row import ParallelTextRow
from machine.jobs.remote_llm_engine_build_job import RemoteLlmEngineBuildJob
from machine.jobs.remote_llm_model_factory import RemoteLlmModelFactory
from machine.jobs.thot.thot_word_alignment_model_factory import ThotWordAlignmentModelFactory
from machine.jobs.translation_file_service import PretranslationInfo
from machine.translation.llm.example import Example
from machine.translation.llm.example_retriever_factory import ExampleRetrieverFactory
from machine.translation.llm.example_retriever_method import ExampleRetrievalMethod
from machine.translation.llm.llm_completion_client import Completion, LlmCompletionClient
from machine.translation.llm.openrouter_llm_completion_client import RefusalError
from machine.translation.llm.remote_llm_engine import RemoteLlmEngine
from machine.utils.phased_progress_reporter import PhasedProgressReporter


def test_build_job_uses_only_nonempty_segment_pairs_as_examples() -> None:
    rows = [
        ParallelTextRow("text", [1], [1], ["hello"], ["hola"]),
        ParallelTextRow("text", [3], [3], [], ["empty source"]),
    ]
    parallel_corpus = ParallelTextCorpus.from_parallel_rows(rows)
    config = SimpleNamespace(
        src_lang="eng",
        trg_lang="spa",
        src_lang_name=None,
        trg_lang_name=None,
        remote_llm=SimpleNamespace(num_workers=4, batch_size=15, num_examples=100),
    )
    model_factory = RemoteLlmModelFactory(config, None, ExampleRetrievalMethod.TFIDF)  # type: ignore[arg-type]
    job = RemoteLlmEngineBuildJob(
        config,
        model_factory,
        translation_file_service=None,  # type: ignore[arg-type]
        word_alignment_model_factory=ThotWordAlignmentModelFactory(SimpleNamespace()),
        completion_client=None,  # type: ignore[arg-type]
    )

    example_count, confidence = job._train_model(
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        parallel_corpus,
        PhasedProgressReporter(None, []),
        None,
    )

    assert example_count == 1
    assert confidence != confidence
    assert model_factory._example_retriever is not None
    assert model_factory._example_retriever.examples == [Example("hello", "hola")]


class _AlwaysRefusingClient(LlmCompletionClient):
    def __init__(self) -> None:
        self.request_count = 0

    def complete(self, messages, logprobs=False, response_schema=None):
        self.request_count += 1
        raise RefusalError(messages, "refused")


def test_model_factory_passes_custom_prompt_to_engine() -> None:
    class RecordingClient(LlmCompletionClient):
        def __init__(self):
            self.messages = []

        def complete(self, messages, logprobs=False):
            self.messages = messages
            return Completion("hola")

    config = SimpleNamespace(
        src_lang="eng",
        trg_lang="spa",
        src_lang_name="English",
        trg_lang_name="Spanish",
        remote_llm=SimpleNamespace(
            num_workers=1,
            batch_size=1,
            num_examples=0,
            prompt={"system_message": "", "instruction_template": "custom {src_lang}: {source}"},
        ),
    )
    client = RecordingClient()
    factory = RemoteLlmModelFactory(config, client, ExampleRetrievalMethod.TFIDF)
    factory.init_example_retriever(ParallelTextCorpus.from_parallel_rows([]))

    factory.create_engine().translate("hello")

    assert client.messages == [{"role": "user", "content": "custom English (eng): hello"}]


def test_drafting_splits_nonconsecutive_verses() -> None:
    class Config(SimpleNamespace):
        def __getitem__(self, key):
            return getattr(self, key)

    config = Config(inference_batch_size=25, remote_llm=SimpleNamespace(num_examples=0, batch_size=25, num_workers=1))
    client = _AlwaysRefusingClient()
    job = RemoteLlmEngineBuildJob(
        config,
        RemoteLlmModelFactory(config, client, ExampleRetrievalMethod.TFIDF),
        None,  # type: ignore[arg-type]
        ThotWordAlignmentModelFactory(config),
        completion_client=client,
    )
    refs = [
        "GEN 1:1-2",
        "GEN 1:2/1:s",
        "GEN 1:3",
        "GEN 1:31",
        "GEN 2:1",
        "EXO 1:1",
        "EXO 1:2",
    ]
    pretranslations = [
        PretranslationInfo(
            corpusId="corpus",
            textId="text",
            sourceRefs=[ref],
            targetRefs=[ref],
            translation=ref,
            sourceTokens=[],
            translationTokens=[],
            alignment="",
            sequenceConfidence=0,
        )
        for ref in refs
    ]
    engine = MagicMock(spec=RemoteLlmEngine)
    engine.translate_batch.side_effect = lambda segments: [
        SimpleNamespace(translation=segment, sequence_confidence=0, error=None) for segment in segments
    ]

    results = list(job._translate(engine, pretranslations, len(pretranslations), lambda _: None, None))

    assert [source for source, _ in results] == refs
    assert [call.args[0] for call in engine.translate_batch.call_args_list] == [refs[:3], refs[3:5], refs[5:]]


def test_build_job_tracks_verse_refs_when_translation_retries_are_exhausted() -> None:
    class _SubscriptableSimpleNamespace(SimpleNamespace):
        def __getitem__(self, key):
            return getattr(self, key)

    config = _SubscriptableSimpleNamespace(
        src_lang="eng",
        trg_lang="spa",
        src_lang_name=None,
        trg_lang_name=None,
        inference_batch_size=15,
        remote_llm=SimpleNamespace(num_workers=4, batch_size=15, num_examples=100),
    )
    client = _AlwaysRefusingClient()
    job = RemoteLlmEngineBuildJob(
        config,
        RemoteLlmModelFactory(config, client, ExampleRetrievalMethod.TFIDF),
        None,  # type: ignore[arg-type]
        ThotWordAlignmentModelFactory(config),
        completion_client=client,
    )
    engine = RemoteLlmEngine(
        client,
        ExampleRetrieverFactory.create_example_retriever(ExampleRetrievalMethod.TFIDF, []),
        "eng",
        "spa",
        num_workers=1,
    )
    pretranslation: PretranslationInfo = {
        "corpusId": "corpus",
        "textId": "GEN",
        "sourceRefs": ["GEN 1:1"],
        "targetRefs": ["GEN 1:1"],
        "translation": "In the beginning",
        "sourceTokens": [],
        "translationTokens": [],
        "alignment": "",
        "sequenceConfidence": 0,
    }

    translated = list(job._translate(engine, [pretranslation], 1, lambda _: None, None))

    assert translated[0][1]["translation"] == ""
    assert client.request_count == 3
    assert [(verse.text_id, verse.source_refs) for verse in job.untranslated_verses] == [("GEN", ("GEN 1:1",))]
