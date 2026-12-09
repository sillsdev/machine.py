from io import BytesIO
from typing import BinaryIO, Dict, Optional

from machine.corpora import ParatextProjectFileHandler, ParatextProjectSettings, UsfmStylesheet
from machine.corpora.paratext_project_text_updater_base import ParatextProjectTextUpdaterBase
from machine.scripture import ENGLISH_VERSIFICATION, Versification


class MemoryParatextProjectFileHandler(ParatextProjectFileHandler):
    def __init__(self, files: Optional[Dict[str, str]]) -> None:
        self.files = files or {}

    def exists(self, file_name: str) -> bool:
        return file_name in self.files

    def open(self, file_name: str) -> BinaryIO:
        return BytesIO(self.files[file_name].encode("utf-8"))

    def find(self, extension: str) -> Optional[str]:
        for name in self.files:
            if name.endswith(extension):
                return name
        return None

    def create_stylesheet(self, file_name: str) -> UsfmStylesheet:
        if file_name in ("usfm.sty", "usfm_sb.sty"):
            return UsfmStylesheet(file_name)
        raise NotImplementedError


class MemoryParatextProjectTextUpdater(ParatextProjectTextUpdaterBase):
    def __init__(self, files: Optional[Dict[str, str]], settings: ParatextProjectSettings) -> None:
        super().__init__(MemoryParatextProjectFileHandler(files), settings)


class DefaultParatextProjectSettings(ParatextProjectSettings):
    def __init__(
        self,
        guid: str = "id",
        name: str = "Test",
        full_name: str = "TestProject",
        encoding: Optional[str] = None,
        versification: Optional[Versification] = None,
        stylesheet: Optional[UsfmStylesheet] = None,
        file_name_prefix: str = "",
        file_name_form: str = "41MAT",
        file_name_suffix: str = "Test.SFM",
        biblical_terms_list_type: str = "Project",
        biblical_terms_project_name: str = "Test",
        biblical_terms_file_name: str = "ProjectBiblicalTerms.xml",
        language_code: str = "en",
        translation_type: str = "Standard",
        normalization_form: str = "Undefined",
        language: str = "",
        visibility: Optional[str] = None,
        allow_invisible_chars: bool = False,
        parent_guid: Optional[str] = None,
        parent_name: Optional[str] = None,
    ):

        super().__init__(
            guid,
            name,
            full_name,
            encoding if encoding is not None else "utf-8",
            versification if versification is not None else ENGLISH_VERSIFICATION,
            stylesheet if stylesheet is not None else UsfmStylesheet("usfm.sty"),
            file_name_prefix,
            file_name_form,
            file_name_suffix,
            biblical_terms_list_type,
            biblical_terms_project_name,
            biblical_terms_file_name,
            language_code,
            translation_type,
            normalization_form,
            language,
            visibility=visibility,
            parent_guid=parent_guid,
            parent_name=parent_name,
            allow_invisible_chars=allow_invisible_chars,
        )
