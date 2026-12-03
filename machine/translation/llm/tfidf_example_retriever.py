from __future__ import annotations

from typing import List, cast

import numpy as np

from ...tokenization.latin_word_tokenizer import LatinWordTokenizer
from .example import Example
from .top_k_example_retriever import TopKExampleRetriever


class TfidfExampleRetriever(TopKExampleRetriever):

    def __init__(self, examples: List[Example]) -> None:
        self._latin_tokenizer = LatinWordTokenizer()
        super().__init__(examples)

    def _fit(self) -> None:
        # TfidfVectorizer rejects a corpus with nothing to put in its vocabulary.
        sources = [ex.source for ex in self._examples]
        if not any(self._tokenize(source) for source in sources):
            self._vectorizer = None
            self._matrix = None
            return
        try:
            import scipy.sparse
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError as error:
            raise ImportError(
                "TF-IDF retrieval requires the 'llm' extra. Install sil-machine with `pip install sil-machine[llm]`."
            ) from error
        self._vectorizer = TfidfVectorizer(
            lowercase=False, tokenizer=self._tokenize, token_pattern=None  # pyright: ignore[reportArgumentType]
        )
        self._matrix = cast(scipy.sparse.csr_matrix, self._vectorizer.fit_transform(sources))

    def _score_examples(self, query: str) -> np.ndarray:
        if self._matrix is None or self._vectorizer is None:
            return np.array([])
        import scipy.sparse

        vector = cast(scipy.sparse.csr_matrix, self._vectorizer.transform([query]))
        return (self._matrix @ vector.T).toarray().ravel()

    def _tokenize(self, text: str) -> List[str]:
        # Strip all punctuation-only tokens
        return [token for token in self._latin_tokenizer.tokenize(text.lower()) if any(c.isalnum() for c in token)]
