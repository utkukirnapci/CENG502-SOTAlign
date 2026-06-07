"""Prepare COCO captions manifests from official annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sotalign.manifests import write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-root", required=True, help="Directory containing val2014/train2014 and annotations.")
    parser.add_argument("--split", default="val2014", choices=("train2014", "val2014"))
    parser.add_argument("--output", required=True, help="Output manifest JSONL path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.coco_root)
    ann_path = root / "annotations" / f"captions_{args.split}.json"
    with open(ann_path, "r", encoding="utf-8") as handle:
        annotations = json.load(handle)

    image_by_id = {image["id"]: image["file_name"] for image in annotations["images"]}
    rows = []
    for annotation in annotations["annotations"]:
        image_id = annotation["image_id"]
        rows.append(
            {
                "id": f"{args.split}_{annotation['id']}",
                "split": args.split,
                "image_id": image_id,
                "image_path": str(root / args.split / image_by_id[image_id]),
                "text": annotation["caption"],
            }
        )
    write_jsonl(rows, args.output)
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
