from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Optional

from tqdm import tqdm
from transformers import GPT2TokenizerFast

from ..config import ExperimentConfig


@dataclass
class WindowRecord:
    page_id: int
    split: str
    start_idx: int
    token_ids: list[int]
    text_window: str
    topic_scores: list[float]
    top1_topic: int

    def to_json(self) -> str:
        payload = {
            "page_id": self.page_id,
            "split": self.split,
            "start_idx": self.start_idx,
            "token_ids": self.token_ids,
            "text_window": self.text_window,
            "topic_scores": self.topic_scores,
            "top1_topic": self.top1_topic,
        }
        return json.dumps(payload, ensure_ascii=False)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "WindowRecord":
        return cls(
            page_id=int(payload["page_id"]),
            split=str(payload.get("split", "train")),
            start_idx=int(payload.get("start_idx", 0)),
            token_ids=[int(tok) for tok in payload.get("token_ids", [])],
            text_window=str(payload.get("text_window", "")),
            topic_scores=[float(x) for x in payload.get("topic_scores", [])],
            top1_topic=int(payload.get("top1_topic", 0)),
        )

    @classmethod
    def from_json(cls, line: str) -> "WindowRecord":
        return cls.from_dict(json.loads(line))


@dataclass
class WindowStats:
    processed: int = 0
    emitted: int = 0
    skipped_short_chars: int = 0
    skipped_short_tokens: int = 0
    splits: dict[str, int] = field(default_factory=lambda: {"train": 0, "val": 0, "test": 0})

    def record_skip_chars(self) -> None:
        self.skipped_short_chars += 1

    def record_skip_tokens(self) -> None:
        self.skipped_short_tokens += 1

    def record_emit(self, split: str) -> None:
        self.emitted += 1
        self.splits[split] = self.splits.get(split, 0) + 1

    def to_dict(self) -> dict[str, int]:
        return {
            "processed": self.processed,
            "emitted": self.emitted,
            "skipped_short_chars": self.skipped_short_chars,
            "skipped_short_tokens": self.skipped_short_tokens,
            **{f"split_{name}": count for name, count in sorted(self.splits.items())},
        }


class WindowBuilder:
    """Constructs mid-article token windows aligned with GPT-2 BPE."""

    def __init__(
        self,
        config: ExperimentConfig,
        rng_seed: int = 13,
        tokenizer_name: Optional[str] = None,
    ) -> None:
        self.config = config
        tokenizer_id = tokenizer_name or config.model
        if tokenizer_id in {"gpt2-small", "gpt2_small"}:
            tokenizer_id = "gpt2"
        # GPT-2 tokenizer ensures BPE alignment with the backbone model.
        self.tokenizer = GPT2TokenizerFast.from_pretrained(tokenizer_id)
        self.tokenizer.model_max_length = int(1e6)
        self.rng = random.Random(rng_seed)

    @staticmethod
    def strip_lead_paragraph(text: str) -> str:
        segments = text.split("\n\n", maxsplit=1)
        if len(segments) == 1:
            return text
        return segments[1]

    def _assign_split(self, page_id: int) -> str:
        # Deterministic hash-based split assignment to avoid leakage.
        rng = random.Random(page_id)
        r = rng.random()
        if r < 0.8:
            return "train"
        if r < 0.9:
            return "val"
        return "test"

    def _sample_window(self, token_ids: list[int]) -> tuple[int, list[int]]:
        window_len = self.config.window_len_bpe
        if len(token_ids) == window_len:
            return 0, token_ids
        max_start = len(token_ids) - window_len
        start = self.rng.randint(0, max_start)
        return start, token_ids[start : start + window_len]

    def iter_records(
        self,
        articles: Iterable[dict[str, object]],
        min_chars: int = 400,
        show_progress: bool = False,
    ) -> Iterator[WindowRecord]:
        self._last_stats = WindowStats()
        window_len = self.config.window_len_bpe
        iterator: Iterable[dict[str, object]]
        if show_progress:
            iterator = tqdm(articles, desc="Sampling windows", unit="article")
        else:
            iterator = articles
        for article in iterator:
            self._last_stats.processed += 1
            page_id = int(article["page_id"])
            raw_text = str(article.get("text", ""))
            if self.config.remove_lead_paragraph:
                raw_text = self.strip_lead_paragraph(raw_text)
            if len(raw_text) < min_chars:
                self._last_stats.record_skip_chars()
                continue

            topic_scores = article.get("topic_scores")
            if topic_scores is None:
                raise ValueError("Article missing 'topic_scores' field")
            scores = [float(x) for x in topic_scores]  # type: ignore[arg-type]
            if not scores:
                raise ValueError(f"Empty topic score vector for page_id={page_id}")

            top1_topic = int(article.get("top1_topic", max(range(len(scores)), key=lambda idx: scores[idx])))

            token_ids = self.tokenizer.encode(raw_text, add_special_tokens=False)
            if len(token_ids) < window_len:
                self._last_stats.record_skip_tokens()
                continue

            start_idx, window_tokens = self._sample_window(token_ids)
            text_window = self.tokenizer.decode(window_tokens)
            split = str(article.get("split") or self._assign_split(page_id))
            record = WindowRecord(
                page_id=page_id,
                split=split,
                start_idx=start_idx,
                token_ids=window_tokens,
                text_window=text_window,
                topic_scores=scores,
                top1_topic=top1_topic,
            )
            self._last_stats.record_emit(split)
            yield record
        if show_progress and isinstance(iterator, tqdm):
            iterator.close()

    def build(
        self,
        articles_path: str | Path,
        output_path: str | Path,
        min_chars: int = 400,
    ) -> WindowStats:
        articles_path = Path(articles_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        def _iter_articles() -> Iterator[dict[str, object]]:
            with articles_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    yield json.loads(line)

        with output_path.open("w", encoding="utf-8") as writer:
            for record in self.iter_records(
                _iter_articles(),
                min_chars=min_chars,
                show_progress=True,
            ):
                writer.write(record.to_json())
                writer.write("\n")

        return getattr(self, "_last_stats", WindowStats())


__all__ = ["WindowBuilder", "WindowRecord", "WindowStats"]
