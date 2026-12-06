"""TF-IDF feature extraction pipeline builders for ReviewTrust Phase 1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for TF-IDF text feature extraction."""

    use_char_ngrams: bool = False
    word_ngram_range: tuple[int, int] = (1, 2)
    char_ngram_range: tuple[int, int] = (3, 5)
    lowercase: bool = True
    sublinear_tf: bool = True
    min_df: int = 2
    max_df: float = 0.95
    max_features: int | None = 20000
    char_max_features: int | None = 20000
    stop_words: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to JSON-compatible dictionary."""
        data = asdict(self)
        data["word_ngram_range"] = list(self.word_ngram_range)
        data["char_ngram_range"] = list(self.char_ngram_range)
        return data


def build_feature_extractor(config: FeatureConfig | None = None) -> TfidfVectorizer | FeatureUnion:
    """Create an unfitted TF-IDF vectorizer or word+char FeatureUnion.

    Important: Must be fit strictly on training data inside a scikit-learn Pipeline
    to prevent vocabulary and IDF leakage from validation or test partitions.
    """
    cfg = config or FeatureConfig()

    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=cfg.word_ngram_range,
        lowercase=cfg.lowercase,
        sublinear_tf=cfg.sublinear_tf,
        min_df=cfg.min_df,
        max_df=cfg.max_df,
        max_features=cfg.max_features,
        stop_words=cfg.stop_words,
        token_pattern=r"(?u)\b\w+\b",
    )

    if not cfg.use_char_ngrams:
        return word_vectorizer

    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=cfg.char_ngram_range,
        lowercase=cfg.lowercase,
        sublinear_tf=cfg.sublinear_tf,
        min_df=max(cfg.min_df, 3),
        max_df=cfg.max_df,
        max_features=cfg.char_max_features,
    )

    return FeatureUnion(
        transformer_list=[
            ("word_tfidf", word_vectorizer),
            ("char_tfidf", char_vectorizer),
        ]
    )
