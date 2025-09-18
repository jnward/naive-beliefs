#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from tqdm import tqdm

from naive_beliefs.config import load_config
from naive_beliefs.nb.stream import MultinomialNBStream, iter_window_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit multinomial NB and emit token-level belief streams")
    parser.add_argument("windows", type=Path, help="Path to sampled windows JSONL")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Experiment config path",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/nb_streams"),
        help="Directory to store per-window NB streams",
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="*",
        default=["train", "val", "test"],
        help="Dataset splits to export",
    )
    parser.add_argument(
        "--no-index",
        action="store_true",
        help="Disable writing an index.jsonl alongside the streams",
    )
    return parser.parse_args()


def fit_model(config_path: Path, windows_path: Path) -> MultinomialNBStream:
    config = load_config(config_path)
    model = MultinomialNBStream(alpha=config.nb.alpha, temperature=config.nb.temperature)
    for record in tqdm(
        (rec for rec in iter_window_records(windows_path) if rec.split == "train"),
        desc="Fitting NB (train split)",
    ):
        model.partial_fit(record)
    model.finalize()
    return model


def export_streams(
    model: MultinomialNBStream,
    windows_path: Path,
    output_dir: Path,
    splits: Iterable[str],
    write_index: bool = True,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    index_file = None
    if write_index:
        index_file = (output_dir / "index.jsonl").open("w", encoding="utf-8")

    try:
        for record in tqdm(iter_window_records(windows_path), desc="Generating NB streams"):
            if record.split not in splits:
                continue
            result = model.stream_record(record)
            split_dir = output_dir / record.split
            split_dir.mkdir(parents=True, exist_ok=True)
            output_path = split_dir / f"{record.page_id}_{record.start_idx}.npz"
            np.savez_compressed(output_path, ell=result.ell, delta_ell=result.delta_ell)
            if index_file is not None:
                meta = {
                    "page_id": record.page_id,
                    "split": record.split,
                    "start_idx": record.start_idx,
                    "path": str(output_path.relative_to(output_dir)),
                    "num_tokens": len(record.token_ids),
                }
                index_file.write(json.dumps(meta))
                index_file.write("\n")
    finally:
        if index_file is not None:
            index_file.close()


def main() -> None:
    args = parse_args()
    model = fit_model(args.config, args.windows)
    export_streams(
        model=model,
        windows_path=args.windows,
        output_dir=args.output_dir,
        splits=args.splits,
        write_index=not args.no_index,
    )


if __name__ == "__main__":
    main()
