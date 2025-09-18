#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from naive_beliefs.config import load_config
from naive_beliefs.data.prep import (
    DEFAULT_DUMP_URL,
    DEFAULT_TOPIC_URL,
    prepare_articles_with_topics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Wikipedia dumps and prepare article/topic JSONL")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to experiment config (used for default data directory)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Destination directory for downloaded assets and outputs",
    )
    parser.add_argument(
        "--dump-url",
        type=str,
        default=DEFAULT_DUMP_URL,
        help="Wikipedia pages-articles-multistream dump URL",
    )
    parser.add_argument(
        "--dump-path",
        type=Path,
        default=None,
        help="Optional path to a pre-downloaded dump (skips download when set)",
    )
    parser.add_argument(
        "--topic-url",
        type=str,
        default=DEFAULT_TOPIC_URL,
        help="ORES articletopic TSV URL",
    )
    parser.add_argument(
        "--topic-path",
        type=Path,
        default=None,
        help="Optional path to a pre-downloaded articletopic TSV (skips download when set)",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=4,
        help="Parallel processes for wikiextractor",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=400,
        help="Minimum character length for article text before inclusion",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of joined articles (useful for smoke tests)",
    )
    parser.add_argument(
        "--wiki",
        type=str,
        default="enwiki",
        help="Wiki database name to keep from the topic dump (default: enwiki)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_dir = args.data_dir or Path(config.paths.data_dir)
    stats = prepare_articles_with_topics(
        dump_url=args.dump_url,
        topic_url=args.topic_url,
        data_dir=data_dir,
        processes=args.processes,
        min_chars=args.min_chars,
        limit=args.limit,
        dump_path=args.dump_path,
        topic_path=args.topic_path,
        wiki_filter=args.wiki,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
