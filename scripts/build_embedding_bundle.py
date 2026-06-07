"""Build an `A/B/X/Y` SOTAlign training bundle from extracted embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", help=".pt file containing paired image/text embeddings.")
    parser.add_argument("--paired-images", help=".pt file containing paired image embeddings and image_ids.")
    parser.add_argument("--paired-texts", help=".pt file containing paired text embeddings and text_ids.")
    parser.add_argument("--unpaired-images", help=".pt file containing image embeddings. Defaults to --paired.")
    parser.add_argument("--unpaired-texts", help=".pt file containing text embeddings. Defaults to --paired.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-pairs", type=int, default=10000)
    parser.add_argument("--pair-offset", type=int, default=0, help="Skip this many matched pairs after shuffling.")
    parser.add_argument("--num-unpaired-images", type=int, default=1000000)
    parser.add_argument("--num-unpaired-texts", type=int, default=1000000)
    parser.add_argument(
        "--exclude-paired-from-unpaired",
        action="store_true",
        help="When IDs are available, do not sample the selected paired rows into X or Y.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _load(path: str | Path) -> dict:
    try:
        payload = torch.load(path, map_location="cpu", mmap=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain a dictionary.")
    return payload


def _images(payload: dict) -> torch.Tensor:
    for key in ("image_embeddings", "images", "A"):
        if key in payload:
            return payload[key]
    raise KeyError("Missing image embeddings.")


def _texts(payload: dict) -> torch.Tensor:
    for key in ("text_embeddings", "texts", "B"):
        if key in payload:
            return payload[key]
    raise KeyError("Missing text embeddings.")


def _ids(payload: dict, key: str) -> list[str]:
    if key not in payload:
        raise KeyError(f"Missing `{key}`.")
    return [str(value) for value in payload[key]]


def _optional_ids(payload: dict, key: str, count: int) -> list[str]:
    if key not in payload:
        return [str(index) for index in range(count)]
    ids = _ids(payload, key)
    if len(ids) < count:
        raise ValueError(f"`{key}` has {len(ids)} rows, but embeddings have at least {count} rows.")
    return ids[:count]


def _validate_paired_rows(payload: dict) -> None:
    if "image_ids" not in payload or "text_ids" not in payload:
        return
    image_ids = [str(value) for value in payload["image_ids"]]
    text_ids = [str(value) for value in payload["text_ids"]]
    if image_ids != text_ids:
        raise ValueError(
            "Paired image/text IDs do not match row-for-row. "
            "Run `python scripts/extract_embeddings.py --manifest ... --output ... --resume` "
            "with the patched extractor to align existing modalities before building a bundle."
        )


def _paired_sources(args: argparse.Namespace) -> tuple[dict, dict, str, str]:
    if args.paired:
        paired = _load(args.paired)
        _validate_paired_rows(paired)
        return paired, paired, args.paired, args.paired
    if args.paired_images and args.paired_texts:
        return _load(args.paired_images), _load(args.paired_texts), args.paired_images, args.paired_texts
    raise ValueError("Provide either `--paired` or both `--paired-images` and `--paired-texts`.")


def _paired_sample_indices(
    image_payload: dict,
    text_payload: dict,
    count: int,
    offset: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, int, list[str]]:
    image_ids = _ids(image_payload, "image_ids")
    text_ids = _ids(text_payload, "text_ids")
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
    common_count = len(image_indices)
    if common_count == 0:
        raise ValueError("No matching image/text ids found across paired sources.")
    if offset < 0:
        raise ValueError("--pair-offset must be non-negative.")
    if offset >= common_count:
        raise ValueError(f"--pair-offset={offset} leaves no matched pairs; only {common_count} common pairs exist.")
    pair_count = min(count, common_count - offset)
    selected = torch.randperm(common_count, generator=generator)[offset : offset + pair_count]
    return (
        torch.tensor(image_indices, dtype=torch.long)[selected],
        torch.tensor(text_indices, dtype=torch.long)[selected],
        common_count,
        [common_ids[index] for index in selected.tolist()],
    )


def _sample(tensor: torch.Tensor, count: int, generator: torch.Generator) -> torch.Tensor:
    count = min(count, tensor.shape[0])
    indices = torch.randperm(tensor.shape[0], generator=generator)[:count]
    return tensor[indices].float().contiguous()


def _sample_embeddings(
    payload: dict,
    tensor_key_fn,
    count: int,
    generator: torch.Generator,
    *,
    id_key: str,
    exclude_ids: set[str] | None = None,
) -> torch.Tensor:
    tensor = tensor_key_fn(payload)
    if not exclude_ids:
        return _sample(tensor, count, generator)
    ids = _ids(payload, id_key)
    if len(ids) != tensor.shape[0]:
        raise ValueError(f"`{id_key}` has {len(ids)} rows, but embeddings have {tensor.shape[0]} rows.")
    allowed = [index for index, row_id in enumerate(ids) if row_id not in exclude_ids]
    if not allowed:
        raise ValueError(f"No rows remain after excluding {len(exclude_ids)} paired IDs from `{id_key}`.")
    allowed_indices = torch.tensor(allowed, dtype=torch.long)
    count = min(count, allowed_indices.shape[0])
    selected = allowed_indices[torch.randperm(allowed_indices.shape[0], generator=generator)[:count]]
    return tensor[selected].float().contiguous()


def main() -> None:
    args = parse_args()
    generator = torch.Generator().manual_seed(args.seed)
    paired_image_payload, paired_text_payload, paired_image_source, paired_text_source = _paired_sources(args)
    default_image_source = args.paired or args.paired_images
    default_text_source = args.paired or args.paired_texts
    unpaired_images = _load(args.unpaired_images or default_image_source)
    unpaired_texts = _load(args.unpaired_texts or default_text_source)

    paired_images = _images(paired_image_payload)
    paired_texts = _texts(paired_text_payload)
    if paired_image_payload is paired_text_payload:
        common_count = min(paired_images.shape[0], paired_texts.shape[0])
        if args.pair_offset < 0:
            raise ValueError("--pair-offset must be non-negative.")
        if args.pair_offset >= common_count:
            raise ValueError(f"--pair-offset={args.pair_offset} leaves no matched pairs; only {common_count} paired rows exist.")
        pair_count = min(args.num_pairs, common_count - args.pair_offset)
        image_pair_indices = torch.randperm(common_count, generator=generator)[args.pair_offset : args.pair_offset + pair_count]
        text_pair_indices = image_pair_indices
        image_ids = _optional_ids(paired_image_payload, "image_ids", common_count)
        pair_ids = [image_ids[index] for index in image_pair_indices.tolist()]
    else:
        image_pair_indices, text_pair_indices, common_count, pair_ids = _paired_sample_indices(
            paired_image_payload,
            paired_text_payload,
            args.num_pairs,
            args.pair_offset,
            generator,
        )
        pair_count = len(image_pair_indices)

    exclude_ids = set(pair_ids) if args.exclude_paired_from_unpaired else None
    bundle = {
        "A": paired_images[image_pair_indices].float().contiguous(),
        "B": paired_texts[text_pair_indices].float().contiguous(),
        "pair_ids": pair_ids,
        "X": _sample_embeddings(
            unpaired_images,
            _images,
            args.num_unpaired_images,
            generator,
            id_key="image_ids",
            exclude_ids=exclude_ids,
        ),
        "Y": _sample_embeddings(
            unpaired_texts,
            _texts,
            args.num_unpaired_texts,
            generator,
            id_key="text_ids",
            exclude_ids=exclude_ids,
        ),
        "metadata": {
            "paired_images": str(paired_image_source),
            "paired_texts": str(paired_text_source),
            "unpaired_images": str(args.unpaired_images or default_image_source),
            "unpaired_texts": str(args.unpaired_texts or default_text_source),
            "num_pairs": pair_count,
            "pair_offset": args.pair_offset,
            "common_pairs": common_count,
            "exclude_paired_from_unpaired": args.exclude_paired_from_unpaired,
        },
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, output)
    print(f"saved bundle: {output}")
    print(f"A: {tuple(bundle['A'].shape)} B: {tuple(bundle['B'].shape)} X: {tuple(bundle['X'].shape)} Y: {tuple(bundle['Y'].shape)}")


if __name__ == "__main__":
    main()
