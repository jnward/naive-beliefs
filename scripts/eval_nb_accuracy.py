#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from naive_beliefs.data.window_builder import WindowRecord


def load_windows(path: Path) -> Dict[Tuple[int, int], WindowRecord]:
    records: Dict[Tuple[int, int], WindowRecord] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            record = WindowRecord.from_dict(payload)
            records[(record.page_id, record.start_idx)] = record
    return records


def evaluate(nb_dir: Path, windows: Dict[Tuple[int, int], WindowRecord], splits: Tuple[str, ...]) -> Dict[str, List[float]]:
    lengths: Dict[str, List[int]] = {split: [] for split in splits}
    correct_counts: Dict[str, np.ndarray] = {}
    total_counts: Dict[str, np.ndarray] = {}

    index_path = nb_dir / "index.jsonl"
    entries: List[dict] = []
    with index_path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            meta = json.loads(raw)
            if meta.get("split") in splits:
                entries.append(meta)

    for entry in tqdm(entries, desc="Evaluating NB accuracy"):
        split = entry["split"]
        key = (entry["page_id"], entry["start_idx"])
        record = windows.get(key)
        if record is None:
            continue
        stream_path = nb_dir / entry["path"]
        data = np.load(stream_path)
        ell = data["ell"]
        ell = ell - ell.max(axis=1, keepdims=True)
        probs = np.exp(ell)
        probs /= probs.sum(axis=1, keepdims=True)

        argmax = probs.argmax(axis=1)
        gt = record.top1_topic

        needed = len(argmax)
        if split not in total_counts:
            total_counts[split] = np.zeros(needed, dtype=np.int64)
            correct_counts[split] = np.zeros(needed, dtype=np.int64)
        elif total_counts[split].shape[0] < needed:
            pad = needed - total_counts[split].shape[0]
            total_counts[split] = np.pad(total_counts[split], (0, pad), constant_values=0)
            correct_counts[split] = np.pad(correct_counts[split], (0, pad), constant_values=0)

        total_counts[split][:needed] += 1
        correct_counts[split][:needed] += (argmax == gt)

    accuracy: Dict[str, List[float]] = {}
    for split in splits:
        if split not in total_counts:
            continue
        totals = total_counts[split]
        correct = correct_counts[split]
        with np.errstate(divide="ignore", invalid="ignore"):
            acc = np.divide(correct, totals, out=np.zeros_like(correct, dtype=np.float64), where=totals > 0)
        accuracy[split] = acc.tolist()
    return accuracy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NB incremental accuracy vs token position")
    parser.add_argument(
        "--windows",
        type=Path,
        default=Path("data/windows_slice1.jsonl"),
        help="Path to windows JSONL",
    )
    parser.add_argument(
        "--nb-dir",
        type=Path,
        default=Path("data/nb_streams_slice1"),
        help="Directory with NB streams",
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="*",
        default=("train", "val", "test"),
        help="Dataset splits to evaluate",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/nb_accuracy_slice1.json"),
        help="Output JSON report",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    windows = load_windows(args.windows)
    accuracy = evaluate(args.nb_dir, windows, tuple(args.splits))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(accuracy, indent=2), encoding="utf-8")
    print(f"Saved accuracy report to {args.output}")


if __name__ == "__main__":
    main()
