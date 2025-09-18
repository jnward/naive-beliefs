#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from transformers import GPT2TokenizerFast

from naive_beliefs.data.window_builder import WindowRecord


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / exp_z.sum(axis=-1, keepdims=True)


def load_windows(path: Path) -> dict[Tuple[int, int], WindowRecord]:
    records: dict[Tuple[int, int], WindowRecord] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            record = WindowRecord.from_dict(payload)
            records[(record.page_id, record.start_idx)] = record
    return records


def pick_samples(index_path: Path, k: int) -> List[dict]:
    with index_path.open("r", encoding="utf-8") as handle:
        entries = [json.loads(line) for line in handle if line.strip()]
    if len(entries) <= k:
        return entries
    return random.sample(entries, k)


def decode_tokens(tokenizer: GPT2TokenizerFast, token_ids: List[int]) -> List[str]:
    pieces: List[str] = []
    for token_id in token_ids:
        pieces.append(tokenizer.decode([token_id]))
    return pieces


def topic_labels(topic_index_path: Path) -> List[str]:
    if not topic_index_path.exists():
        return [f"topic_{i}" for i in range(64)]
    payload = json.loads(topic_index_path.read_text(encoding="utf-8"))
    return payload.get("topics", [f"topic_{i}" for i in range(64)])


def plot_sample(
    record: WindowRecord,
    stream_path: Path,
    topic_names: List[str],
    tokenizer: GPT2TokenizerFast,
    output_dir: Path,
    top_k: int = 4,
    highlight_tokens: int = 8,
) -> None:
    data = np.load(stream_path)
    ell = data["ell"]
    delta = data["delta_ell"]
    probs = softmax(ell)

    top_topics = np.argsort(record.topic_scores)[::-1][:top_k]
    primary_topic = top_topics[0]
    top_topic_labels = [topic_names[idx] if idx < len(topic_names) else f"topic_{idx}" for idx in top_topics]

    token_text = decode_tokens(tokenizer, record.token_ids)
    xs = np.arange(len(token_text))

    fig, ax = plt.subplots(figsize=(14, 4))
    for topic_idx, label in zip(top_topics, top_topic_labels):
        display_label = label
        line_kwargs = {}
        if topic_idx == primary_topic:
            display_label = f"{label} (primary)"
            line_kwargs = {"linewidth": 2.0}
        ax.plot(xs, probs[:, topic_idx], label=display_label, **line_kwargs)

    prob_primary = probs[:, primary_topic]
    prob_change = prob_primary - np.concatenate(([prob_primary[0]], prob_primary[:-1]))
    positive_mask = prob_change > 0
    if positive_mask.any():
        candidate_idx = np.flatnonzero(positive_mask)
        scores = prob_change[positive_mask]
        sorted_idx = candidate_idx[np.argsort(scores)[::-1]]
    else:
        scores = prob_change
        sorted_idx = np.argsort(scores)[::-1]

    important_indices = sorted_idx[:highlight_tokens]

    for idx in important_indices:
        ax.axvspan(idx - 0.5, idx + 0.5, color="gold", alpha=0.15)

    ax.set_ylim(0, 1)
    ax.set_xlim(0, len(token_text) - 1)
    ax.set_ylabel("Probability")
    ax.set_xlabel("Token")
    ax.legend(loc="upper right")
    primary_label = top_topic_labels[0] if top_topic_labels else f"topic_{primary_topic}"
    ax.set_title(
        f"page_id={record.page_id} start={record.start_idx} | primary topic: {primary_label}"
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(token_text, rotation=90, fontsize=6)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"nb_stream_page{record.page_id}_start{record.start_idx}.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize NB belief streams for sampled windows")
    parser.add_argument(
        "--windows",
        type=Path,
        default=Path("data/windows_slice1.jsonl"),
        help="Path to windows JSONL (default: data/windows_slice1.jsonl)",
    )
    parser.add_argument(
        "--nb-dir",
        type=Path,
        default=Path("data/nb_streams_slice1"),
        help="Directory with NB streams and index.jsonl (default: data/nb_streams_slice1)",
    )
    parser.add_argument(
        "--topic-index",
        type=Path,
        default=Path("data/topic_index.json"),
        help="Path to topic index JSON (default: data/topic_index.json)",
    )
    parser.add_argument("--samples", type=int, default=3, help="Number of windows to visualize")
    parser.add_argument("--output-dir", type=Path, default=Path("figs/nb_streams"))
    parser.add_argument("--seed", type=int, default=7, help="Random seed for sampling")
    parser.add_argument("--top-k", type=int, default=4, help="Number of topics to plot")
    parser.add_argument("--highlight", type=int, default=8, help="Number of tokens to highlight by |ΔLLR|")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    index_path = args.nb_dir / "index.jsonl"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing NB index at {index_path}")

    windows = load_windows(args.windows)
    samples = pick_samples(index_path, args.samples)
    topics = topic_labels(args.topic_index)
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    for entry in samples:
        key = (entry["page_id"], entry["start_idx"])
        record = windows.get(key)
        if record is None:
            continue
        stream_path = args.nb_dir / entry["path"]
        plot_sample(
            record=record,
            stream_path=stream_path,
            topic_names=topics,
            tokenizer=tokenizer,
            output_dir=args.output_dir,
            top_k=args.top_k,
            highlight_tokens=args.highlight,
        )


if __name__ == "__main__":
    main()
