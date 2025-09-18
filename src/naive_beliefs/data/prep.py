from __future__ import annotations

import bz2
import csv
import json
import sqlite3
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np
import requests
from tqdm import tqdm

DEFAULT_DUMP_URL = "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles-multistream.xml.bz2"
DEFAULT_TOPIC_URL = "https://analytics.wikimedia.org/published/datasets/one-off/ores/articletopic/enwiki-latest-articletopic.tsv.bz2"


@dataclass
class ExtractedPage:
    page_id: int
    title: str
    text: str


def download_file(url: str, dest: Path, chunk_size: int = 1 << 20) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        progress = tqdm(total=total, unit="B", unit_scale=True, desc=f"Downloading {dest.name}")
        with dest.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    handle.write(chunk)
                    progress.update(len(chunk))
        progress.close()
    return dest


def _strip_tag(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _simple_extract_dump(dump_path: Path, output_dir: Path) -> None:
    """Fallback extractor when wikiextractor is unavailable."""
    opener = bz2.open if dump_path.suffix == ".bz2" else open
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_path = output_dir / "AA" / "wiki_00.json"
    shard_path.parent.mkdir(parents=True, exist_ok=True)

    def _extract_page_payload(page_elem: ET.Element) -> dict[str, object]:
        title = ""
        page_id: int | None = None
        text_value = ""
        for child in page_elem:
            tag = _strip_tag(child.tag)
            if tag == "title":
                title = child.text or ""
            elif tag == "id" and page_id is None:
                try:
                    page_id = int(child.text) if child.text else None
                except ValueError:
                    page_id = None
            elif tag == "revision":
                for sub in child:
                    if _strip_tag(sub.tag) == "text":
                        text_value = sub.text or ""
                        break
        return {
            "id": page_id or 0,
            "title": title,
            "text": text_value,
        }

    with opener(dump_path, mode="rt", encoding="utf-8", errors="ignore") as handle, shard_path.open(
        "w", encoding="utf-8"
    ) as writer:
        context = ET.iterparse(handle, events=("end",))
        for _event, elem in context:
            if _strip_tag(elem.tag) != "page":
                continue
            payload = _extract_page_payload(elem)
            writer.write(json.dumps(payload, ensure_ascii=False))
            writer.write("\n")
            elem.clear()


def run_wikiextractor(dump_path: Path, output_dir: Path, processes: int = 4) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    sentinel = output_dir / "_SUCCESS"
    if sentinel.exists():
        return output_dir
    cmd = [
        "wikiextractor",
        str(dump_path),
        "--json",
        "--no_templates",
        "--processes",
        str(processes),
        "-o",
        str(output_dir),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(
            "wikiextractor failed (falling back to simple parser):\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}\n"
        )
        _simple_extract_dump(dump_path, output_dir)
        sentinel.touch()
        return output_dir
    sentinel.touch()
    return output_dir


def iter_extracted_pages(extract_dir: Path, min_chars: int = 0) -> Iterator[ExtractedPage]:
    json_files = sorted(extract_dir.rglob("*.json"))
    for path in json_files:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                page_id = int(payload.get("id") or payload.get("page_id"))
                title = str(payload.get("title", ""))
                text = str(payload.get("text", ""))
                if len(text) < min_chars:
                    continue
                yield ExtractedPage(page_id=page_id, title=title, text=text)


def _sqlite_connection(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS topics (
            page_id INTEGER PRIMARY KEY,
            top1_topic INTEGER NOT NULL,
            scores BLOB NOT NULL
        )
        """
    )
    return conn


EXTRA_TOPIC_META = {"wiki_db", "qid", "pid", "page_id", "pageid", "num_outlinks"}


def _detect_topic_columns(fieldnames: Sequence[str]) -> List[str]:
    if not fieldnames:
        return []
    probability_cols = [name for name in fieldnames if name.startswith("probability.")]
    if probability_cols:
        return probability_cols
    return [name for name in fieldnames if name not in EXTRA_TOPIC_META]


def ingest_topic_scores(
    topic_path: Path,
    db_path: Path,
    wiki_filter: Optional[str] = None,
) -> List[str]:
    conn = _sqlite_connection(db_path)
    opener = bz2.open if topic_path.suffix == ".bz2" else open
    with opener(topic_path, mode="rt", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError("articletopic file missing header")
        topic_columns = _detect_topic_columns(reader.fieldnames)
        if not topic_columns:
            raise ValueError("No probability.* columns found in articletopic file")
        topic_names = [col.split("probability.", 1)[1] if col.startswith("probability.") else col for col in topic_columns]
        with conn:
            for row in tqdm(reader, desc="Indexing topic scores", unit="row"):
                wiki_db = row.get("wiki_db")
                if wiki_filter and wiki_db and wiki_db != wiki_filter:
                    continue
                page_id_raw = row.get("page_id")
                if page_id_raw:
                    page_id = int(page_id_raw)
                else:
                    pid_raw = row.get("pid")
                    if not pid_raw:
                        continue
                    page_id = int(pid_raw)
                scores = np.array([float(row.get(col, "0") or 0.0) for col in topic_columns], dtype=np.float32)
                prediction = row.get("prediction") or ""
                try:
                    top1_topic = topic_names.index(prediction)
                except ValueError:
                    top1_topic = int(np.argmax(scores))
                conn.execute(
                    "INSERT OR REPLACE INTO topics (page_id, top1_topic, scores) VALUES (?, ?, ?)",
                    (page_id, int(top1_topic), scores.tobytes()),
                )
    return topic_names


def lookup_topic_scores(conn: sqlite3.Connection, page_id: int) -> Optional[tuple[int, List[float]]]:
    cursor = conn.execute("SELECT top1_topic, scores FROM topics WHERE page_id = ?", (page_id,))
    row = cursor.fetchone()
    if row is None:
        return None
    top1_topic, blob = row
    scores = np.frombuffer(blob, dtype=np.float32).tolist()
    return int(top1_topic), scores


def join_articles_with_topics(
    extract_dir: Path,
    db_path: Path,
    output_path: Path,
    min_chars: int = 400,
    limit: Optional[int] = None,
) -> Dict[str, int]:
    conn = sqlite3.connect(db_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    emitted = 0
    skipped_no_topic = 0
    total_topics = conn.execute("SELECT COUNT(*) FROM topics").fetchone()[0]
    progress = tqdm(
        total=total_topics if total_topics else None,
        desc="Joining articles",
        unit="article",
    )
    with output_path.open("w", encoding="utf-8") as writer:
        for page in iter_extracted_pages(extract_dir, min_chars=min_chars):
            result = lookup_topic_scores(conn, page.page_id)
            if result is None:
                skipped_no_topic += 1
            else:
                top1_topic, scores = result
                payload = {
                    "page_id": page.page_id,
                    "title": page.title,
                    "text": page.text,
                    "topic_scores": scores,
                    "top1_topic": top1_topic,
                }
                writer.write(json.dumps(payload, ensure_ascii=False))
                writer.write("\n")
                emitted += 1
                if limit is not None and emitted >= limit:
                    progress.update(1)
                    break
            progress.update(1)
    progress.close()
    return {
        "emitted": emitted,
        "skipped_no_topic": skipped_no_topic,
    }


def prepare_articles_with_topics(
    dump_url: str,
    topic_url: str,
    data_dir: Path,
    processes: int = 4,
    min_chars: int = 400,
    limit: Optional[int] = None,
    dump_path: Optional[Path] = None,
    topic_path: Optional[Path] = None,
    wiki_filter: Optional[str] = "enwiki",
) -> Dict[str, object]:
    data_dir.mkdir(parents=True, exist_ok=True)
    resolved_dump_path = Path(dump_path) if dump_path is not None else data_dir / Path(dump_url).name
    resolved_topic_path = Path(topic_path) if topic_path is not None else data_dir / Path(topic_url).name
    if dump_path is None:
        download_file(dump_url, resolved_dump_path)
    if topic_path is None:
        download_file(topic_url, resolved_topic_path)

    extract_dir = data_dir / "extracted"
    run_wikiextractor(resolved_dump_path, extract_dir, processes=processes)

    topics_db = data_dir / "topics.db"
    topic_names_path = data_dir / "topic_index.json"
    if not topics_db.exists():
        topic_names = ingest_topic_scores(resolved_topic_path, topics_db, wiki_filter=wiki_filter)
        topic_names_path.write_text(json.dumps({"topics": topic_names}, indent=2), encoding="utf-8")
    else:
        if topic_names_path.exists():
            topic_names = json.loads(topic_names_path.read_text(encoding="utf-8")).get("topics", [])
        else:
            topic_names = []
    output_path = data_dir / "articles_with_topics.jsonl"
    stats = join_articles_with_topics(
        extract_dir=extract_dir,
        db_path=topics_db,
        output_path=output_path,
        min_chars=min_chars,
        limit=limit,
    )
    stats.update(
        {
            "dump_path": str(resolved_dump_path),
            "topic_path": str(resolved_topic_path),
            "extract_dir": str(extract_dir),
            "topics_db": str(topics_db),
            "topic_index": str(topic_names_path),
            "articles_jsonl": str(output_path),
            "topic_count": len(topic_names),
        }
    )
    return stats


__all__ = [
    "DEFAULT_DUMP_URL",
    "DEFAULT_TOPIC_URL",
    "ExtractedPage",
    "prepare_articles_with_topics",
    "download_file",
    "run_wikiextractor",
    "ingest_topic_scores",
    "join_articles_with_topics",
]
