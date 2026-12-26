import sys

if sys.platform == "darwin":
    from pytest import skip

    skip("skipping Hugging Face tests on MacOS", allow_module_level=True)

from pathlib import Path

from transformers import Seq2SeqTrainingArguments

from machine.corpora import DictionaryTextCorpus, MemoryText, TextRow
from machine.translation.huggingface import HuggingFaceNmtModel

PARENT_MODEL_NAME = "stas/tiny-m2m_100"


def test_save_trainer_copies_model_to_model_path(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    with _create_model(model_path, output_dir=tmp_path / "output") as model:
        _train_and_save(model)

        assert (model_path / "config.json").is_file()
        assert model.translate("una habitación individual por semana") is not None


def test_save_trainer_resets_engine(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    with _create_model(model_path, output_dir=model_path) as model:
        _train_and_save(model)
        first_engine = model._get_engine()
        _train_and_save(model)

        assert model._get_engine() is not first_engine


def _create_model(model_path: Path, output_dir: Path) -> HuggingFaceNmtModel:
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir), max_steps=1, per_device_train_batch_size=1, report_to="none"
    )
    return HuggingFaceNmtModel(
        model_path, PARENT_MODEL_NAME, training_args, src_lang="es", tgt_lang="en", max_length=20
    )


def _train_and_save(model: HuggingFaceNmtModel) -> None:
    source_corpus = DictionaryTextCorpus([MemoryText("text1", [_row(1, "¿Tiene teléfono?"), _row(2, "Por favor.")])])
    target_corpus = DictionaryTextCorpus(
        [MemoryText("text1", [_row(1, "Does it have a telephone?"), _row(2, "Please.")])]
    )
    with model.create_trainer(source_corpus.align_rows(target_corpus)) as trainer:
        trainer.train()
        trainer.save()


def _row(row_ref: int, text: str) -> TextRow:
    return TextRow("text1", row_ref, segment=[text])
