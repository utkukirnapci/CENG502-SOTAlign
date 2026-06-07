"""Merge image/text modalities from separate embedding files by row id."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-source", required=True, help=".pt file containing image_embeddings and image_ids.")
    parser.add_argument("--text-source", required=True, help=".pt file containing text_embeddings and text_ids.")
    parser.add_argument("--output", required=True, help="Merged output .pt file.")
    return parser.parse_args()


def load_payload(path: str | Path) -> dict:
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain a dictionary.")
    return payload


def require(payload: dict, key: str, source: str) -> object:
    if key not in payload:
        raise KeyError(f"{source} is missing `{key}`.")
    return payload[key]


def main() -> None:
    args = parse_args()
    image_payload = load_payload(args.image_source)
    text_payload = load_payload(args.text_source)

    image_embeddings = require(image_payload, "image_embeddings", args.image_source)
    text_embeddings = require(text_payload, "text_embeddings", args.text_source)
    image_ids = [str(value) for value in require(image_payload, "image_ids", args.image_source)]
    text_ids = [str(value) for value in require(text_payload, "text_ids", args.text_source)]

    text_index_by_id = {value: index for index, value in enumerate(text_ids)}
    image_indices: list[int] = []
    text_indices: list[int] = []
    common_ids: list[str] = []
    for image_index, image_id in enumerate(image_ids):
        text_index = text_index_by_id.get(image_id)
        if text_index is None:
            continue
        image_indices.append(image_index)
        text_indices.append(text_index)
        common_ids.append(image_id)

    if not common_ids:
        raise ValueError("No matching image/text ids found.")

    image_index_tensor = torch.tensor(image_indices)
    text_index_tensor = torch.tensor(text_indices)
    output = dict(text_payload)
    output["image_embeddings"] = image_embeddings[image_index_tensor].contiguous()
    output["text_embeddings"] = text_embeddings[text_index_tensor].contiguous()
    output["image_ids"] = common_ids
    output["text_ids"] = common_ids
    output["ids"] = common_ids

    if "image_group_ids" in image_payload:
        image_group_ids = list(image_payload["image_group_ids"])
        output["image_group_ids"] = [image_group_ids[index] for index in image_indices]
        output["group_ids"] = list(output["image_group_ids"])
    if "text_group_ids" in text_payload:
        text_group_ids = list(text_payload["text_group_ids"])
        output["text_group_ids"] = [text_group_ids[index] for index in text_indices]

    metadata = dict(output.get("metadata", {}))
    metadata["image_source"] = str(args.image_source)
    metadata["text_source"] = str(args.text_source)
    output["metadata"] = metadata

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, output_path)
    print(f"saved merged embeddings: {output_path}")
    print(f"image source rows: {len(image_ids)}")
    print(f"text source rows: {len(text_ids)}")
    print(f"common rows: {len(common_ids)}")
    print(f"image_embeddings: {tuple(output['image_embeddings'].shape)}")
    print(f"text_embeddings: {tuple(output['text_embeddings'].shape)}")


if __name__ == "__main__":
    main()
