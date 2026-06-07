"""Manifest helpers for dataset preparation and feature extraction."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ManifestRow:
    id: str
    text: str | None = None
    image_path: str | None = None
    image_url: str | None = None
    split: str | None = None


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows: Iterable[dict], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_cc3m_tsv(path: str | Path, *, split: str, image_root: str | Path | None = None) -> list[dict]:
    """Read official Conceptual Captions TSV into a JSONL-style row list."""
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for index, parts in enumerate(reader):
            if len(parts) < 2:
                continue
            caption, image_url = parts[0], parts[1]
            row_id = f"{split}_{index:08d}"
            row = {
                "id": row_id,
                "split": split,
                "text": caption,
                "image_url": image_url,
            }
            if image_root is not None:
                row["image_path"] = str(Path(image_root) / split / f"{index:08d}.jpg")
            rows.append(row)
    return rows


def write_cc3m_header_tsv(rows: Iterable[dict], path: str | Path) -> None:
    """Write a header TSV compatible with `img2dataset`."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("caption", "image_url"), delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({"caption": row["text"], "image_url": row["image_url"]})
