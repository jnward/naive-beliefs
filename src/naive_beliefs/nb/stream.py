from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from ..config import ExperimentConfig
from ..data.window_builder import WindowRecord


@dataclass
class NBStreamResult:
    ell: np.ndarray  # shape (T, K)
    delta_ell: np.ndarray  # shape (T, K)


class MultinomialNBStream:
    """Naive Bayes model emitting cumulative and incremental log-likelihoods."""

    def __init__(
        self,
        alpha: float = 1.0,
        temperature: float = 1.0,
        num_topics: int | None = None,
        vocab_size: int | None = None,
    ) -> None:
        self.alpha = float(alpha)
        self.temperature = float(max(temperature, 1e-6))
        self.num_topics = num_topics
        self.vocab_size = vocab_size
        self._feature_counts: np.ndarray | None = None
        self._token_totals: np.ndarray | None = None
        self._topic_priors: np.ndarray | None = None
        self._feature_log_prob: np.ndarray | None = None
        self._class_log_prior: np.ndarray | None = None
        self._fitted = False

    def _ensure_arrays(self, num_topics: int, vocab_size: int) -> None:
        if self._feature_counts is None:
            self._feature_counts = np.zeros((num_topics, vocab_size), dtype=np.float64)
            self._token_totals = np.zeros(num_topics, dtype=np.float64)
            self._topic_priors = np.zeros(num_topics, dtype=np.float64)
            self.num_topics = num_topics
            self.vocab_size = vocab_size
        else:
            if num_topics != self.num_topics:
                raise ValueError(f"num_topics mismatch: expected {self.num_topics}, got {num_topics}")
            if vocab_size > self.vocab_size:
                self._resize_vocab(vocab_size)

    def _resize_vocab(self, new_size: int) -> None:
        assert self._feature_counts is not None
        assert self._token_totals is not None
        assert self._topic_priors is not None
        if new_size <= self.vocab_size:
            return
        growth = np.zeros((self.num_topics, new_size - self.vocab_size), dtype=np.float64)
        self._feature_counts = np.hstack([self._feature_counts, growth])
        self.vocab_size = new_size

    def partial_fit(self, record: WindowRecord) -> None:
        token_ids = record.token_ids
        if not token_ids:
            return
        scores = np.asarray(record.topic_scores, dtype=np.float64)
        if scores.ndim != 1:
            raise ValueError("topic_scores must be a 1-D array")
        if scores.sum() <= 0:
            scores = np.zeros_like(scores)
            scores[record.top1_topic] = 1.0
        else:
            scores = scores / scores.sum()

        num_topics = len(scores)
        vocab_size = self.vocab_size or (max(token_ids) + 1)
        vocab_size = max(vocab_size, max(token_ids) + 1)
        self._ensure_arrays(num_topics=num_topics, vocab_size=vocab_size)

        assert self._feature_counts is not None
        assert self._token_totals is not None
        assert self._topic_priors is not None

        for topic_idx, weight in enumerate(scores):
            if weight <= 0:
                continue
            np.add.at(self._feature_counts[topic_idx], token_ids, weight)
            self._token_totals[topic_idx] += weight * len(token_ids)
            self._topic_priors[topic_idx] += weight

    def fit(self, records: Iterable[WindowRecord]) -> None:
        for record in records:
            self.partial_fit(record)

    def finalize(self) -> None:
        if self._feature_counts is None or self._token_totals is None or self._topic_priors is None:
            raise RuntimeError("Model has not seen any data; call fit() first")
        counts = self._feature_counts + self.alpha
        denom = self._token_totals[:, None] + self.alpha * self.vocab_size
        self._feature_log_prob = np.log(counts) - np.log(denom)
        prior = self._topic_priors + self.alpha
        self._class_log_prior = np.log(prior) - np.log(prior.sum())
        self._fitted = True

    def stream_tokens(self, token_ids: Sequence[int]) -> NBStreamResult:
        if not self._fitted:
            raise RuntimeError("Call finalize() before streaming tokens")
        assert self._feature_log_prob is not None
        assert self._class_log_prior is not None
        token_ids = list(token_ids)
        t_steps = len(token_ids)
        if t_steps == 0:
            zeros = np.zeros((0, self.num_topics), dtype=np.float64)
            return NBStreamResult(ell=zeros, delta_ell=zeros)

        ell = np.zeros((t_steps, self.num_topics), dtype=np.float64)
        delta = np.zeros_like(ell)
        running = self._class_log_prior.copy()
        if self.temperature != 1.0:
            running = running / self.temperature
        for idx, token in enumerate(token_ids):
            if token >= self._feature_log_prob.shape[1]:
                raise IndexError(f"Token id {token} exceeds fitted vocabulary size {self._feature_log_prob.shape[1]}")
            increment = self._feature_log_prob[:, token]
            if self.temperature != 1.0:
                increment = increment / self.temperature
            running = running + increment
            ell[idx] = running
            delta[idx] = increment
        return NBStreamResult(ell=ell, delta_ell=delta)

    def stream_record(self, record: WindowRecord) -> NBStreamResult:
        return self.stream_tokens(record.token_ids)


def iter_window_records(path: str | Path) -> Iterator[WindowRecord]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            yield WindowRecord.from_dict(payload)


def fit_nb_from_windows(config: ExperimentConfig, windows_path: str | Path) -> MultinomialNBStream:
    model = MultinomialNBStream(alpha=config.nb.alpha, temperature=config.nb.temperature)
    for record in iter_window_records(windows_path):
        if record.split != "train":
            continue
        model.partial_fit(record)
    model.finalize()
    return model


__all__ = [
    "MultinomialNBStream",
    "NBStreamResult",
    "iter_window_records",
    "fit_nb_from_windows",
]
