"""Create a JSONL manifest from an img2dataset `files` output directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sotalign.manifests import write_jsonl


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="img2dataset output folder.")
    parser.add_argument("--output", required=True, help="Output JSONL manifest path.")
    parser.add_argument("--split", default="train")
    return parser.parse_args()


def find_image_for_json(json_path: Path) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = json_path.with_suffix(extension)
        if candidate.exists():
            return candidate
    return None


def pick_text(metadata: dict) -> str | None:
    for key in ("caption", "text", "TEXT"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def main() -> None:
    args = parse_args()
    root = Path(args.input)
    rows = []
    for index, json_path in enumerate(sorted(root.rglob("*.json"))):
        image_path = find_image_for_json(json_path)
        if image_path is None:
            continue
        with open(json_path, "r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        text = pick_text(metadata)
        if text is None:
            continue
        rows.append(
            {
                "id": f"{args.split}_{index:08d}",
                "split": args.split,
                "image_path": str(image_path),
                "text": text,
                "image_url": metadata.get("url"),
            }
        )

    write_jsonl(rows, args.output)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
