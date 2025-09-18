#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from naive_beliefs.config import load_config
from naive_beliefs.data.window_builder import WindowBuilder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build mid-article windows from Wikipedia text JSONL")
    parser.add_argument("articles", type=Path, help="Path to JSONL with raw article text and topic scores")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to experiment YAML config",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/windows.jsonl"),
        help="Destination JSONL path for sampled windows",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=400,
        help="Minimum character length after removing the lead paragraph",
    )
    parser.add_argument(
        "--rng-seed",
        type=int,
        default=13,
        help="Seed controlling uniform window sampling",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional tokenizer identifier (defaults to config.model)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    builder = WindowBuilder(config=config, rng_seed=args.rng_seed, tokenizer_name=args.tokenizer)
    stats = builder.build(articles_path=args.articles, output_path=args.output, min_chars=args.min_chars)
    print(json.dumps(stats.to_dict(), indent=2))


if __name__ == "__main__":
    main()
