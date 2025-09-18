#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def load_accuracy(path: Path) -> Dict[str, List[float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {split: np.array(values, dtype=np.float64) for split, values in payload.items()}


def compute_prior_baseline(topic_index_path: Path, windows_path: Path) -> float:
    counts: Dict[int, int] = {}
    with windows_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            top = int(payload.get("top1_topic", 0))
            counts[top] = counts.get(top, 0) + 1
    if not counts:
        return 0.0
    total = sum(counts.values())
    return max(counts.values()) / total


def plot_accuracy(accuracy: Dict[str, np.ndarray], baseline: float, output: Path) -> None:
    plt.figure(figsize=(8, 5))
    for split, values in accuracy.items():
        xs = np.arange(1, len(values) + 1)
        plt.plot(xs, values, label=split)
    plt.axhline(baseline, color="gray", linestyle="--", label="global prior")
    plt.xlabel("Token position")
    plt.ylabel("Top-1 accuracy")
    plt.ylim(0, 1)
    plt.title("NB incremental top-1 accuracy")
    plt.legend()
    plt.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=200)
    plt.close()


def summarize(accuracy: Dict[str, np.ndarray]) -> List[str]:
    lines: List[str] = []
    for split, values in accuracy.items():
        final = values[values > 0][-1] if values.size and values.sum() > 0 else 0.0
        mid_idx = len(values) // 2
        mid = values[mid_idx]
        lines.append(f"{split}: final={final:.3f}, halfway={mid:.3f}")
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot NB incremental accuracy curves")
    parser.add_argument(
        "--accuracy-json",
        type=Path,
        default=Path("reports/nb_accuracy_slice1.json"),
        help="JSON file from eval_nb_accuracy.py",
    )
    parser.add_argument(
        "--windows",
        type=Path,
        default=Path("data/windows_slice1.jsonl"),
        help="Windows JSONL (for baseline stats)",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("figs/nb_accuracy_slice1.png"),
        help="Output PNG path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    accuracy = load_accuracy(args.accuracy_json)
    baseline = compute_prior_baseline(Path("data/topic_index.json"), args.windows)
    plot_accuracy(accuracy, baseline, args.plot)
    for line in summarize(accuracy):
        print(line)
    print(f"Saved plot to {args.plot}")


if __name__ == "__main__":
    main()
