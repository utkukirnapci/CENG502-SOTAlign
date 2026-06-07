"""Extract frozen image and text embeddings from a JSONL manifest."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import warnings

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sotalign.encoders import ImageEncoder, TextEncoder
from sotalign.manifests import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="JSONL file with `id`, `image_path`, and/or `text` fields.")
    parser.add_argument("--output", required=True, help="Output .pt path.")
    parser.add_argument("--image-encoder", help="Hugging Face image model name.")
    parser.add_argument("--text-encoder", help="Hugging Face text model name.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--text-batch-size", type=int)
    parser.add_argument("--text-outer-chunk-size", type=int, default=1024)
    parser.add_argument("--max-text-length", type=int, default=512)
    parser.add_argument("--min-image-size", type=int, default=16, help="Skip images with width or height below this value.")
    parser.add_argument("--max-image-pixels", type=int, default=50_000_000, help="Skip very large images above this pixel count.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--image-dtype", default="auto", choices=("auto", "float32", "float16", "bfloat16"))
    parser.add_argument("--text-dtype", default="auto", choices=("auto", "float32", "float16", "bfloat16"))
    parser.add_argument("--image-quantization", default="none", choices=("none", "8bit", "4bit"))
    parser.add_argument("--text-quantization", default="none", choices=("none", "8bit", "4bit"))
    parser.add_argument("--text-pooling", default="auto", choices=("auto", "mean", "last"))
    parser.add_argument("--text-instruction", default="", help="Instruction string passed to text models exposing encode().")
    parser.add_argument("--attn-implementation", help="Optional Transformers attention implementation, e.g. flash_attention_2.")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="Merge into existing output if it exists.")
    parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def save_payload(payload: dict[str, object], output: Path) -> None:
    align_existing_modalities(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    print(f"saved embeddings: {output}")


def row_group_ids(rows: list[dict]) -> list[str]:
    group_ids: list[str] = []
    for row in rows:
        value = row.get("image_id", row.get("id"))
        group_ids.append(str(value))
    return group_ids


def align_existing_modalities(payload: dict[str, object]) -> None:
    required = ("image_embeddings", "text_embeddings", "image_ids", "text_ids")
    if not all(key in payload for key in required):
        return

    image_ids = [str(value) for value in payload["image_ids"]]
    text_ids = [str(value) for value in payload["text_ids"]]
    if image_ids == text_ids:
        payload["ids"] = image_ids
        if "image_group_ids" in payload:
            payload["group_ids"] = list(payload["image_group_ids"])
        return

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
        raise ValueError("Image and text embeddings have no matching ids; cannot align modalities.")

    before = (len(image_ids), len(text_ids))
    image_index_tensor = torch.tensor(image_indices)
    text_index_tensor = torch.tensor(text_indices)
    payload["image_embeddings"] = payload["image_embeddings"][image_index_tensor].contiguous()
    payload["text_embeddings"] = payload["text_embeddings"][text_index_tensor].contiguous()
    payload["image_ids"] = common_ids
    payload["text_ids"] = common_ids
    if "image_group_ids" in payload:
        image_group_ids = list(payload["image_group_ids"])
        payload["image_group_ids"] = [image_group_ids[index] for index in image_indices]
        payload["group_ids"] = list(payload["image_group_ids"])
    if "text_group_ids" in payload:
        text_group_ids = list(payload["text_group_ids"])
        payload["text_group_ids"] = [text_group_ids[index] for index in text_indices]
    payload["ids"] = common_ids
    print(f"aligned image/text embeddings by id: image={before[0]} text={before[1]} common={len(common_ids)}")


def load_existing_payload(output: Path, *, resume: bool) -> dict[str, object]:
    if resume and output.exists():
        print(f"resuming existing embeddings file: {output}")
        payload = torch.load(output, map_location="cpu")
        if not isinstance(payload, dict):
            raise TypeError(f"Existing output is not a dictionary: {output}")
        return payload
    return {}


def _load_pillow():
    try:
        from PIL import Image
    except ImportError as error:
        raise ImportError("Image validation requires Pillow. Install it with `pip install pillow`.") from error
    return Image


def filter_image_rows(rows: list[dict], *, min_size: int, max_pixels: int) -> list[dict]:
    Image = _load_pillow()
    filtered: list[dict] = []
    skipped_missing = 0
    skipped_invalid = 0
    skipped_tiny = 0
    skipped_huge = 0

    for row in rows:
        path_value = row.get("image_path")
        if not path_value:
            skipped_missing += 1
            continue
        path = Path(path_value)
        if not path.exists():
            skipped_missing += 1
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(path) as image:
                    width, height = image.size
        except Image.DecompressionBombWarning:
            skipped_huge += 1
            continue
        except Exception:
            skipped_invalid += 1
            continue

        if width < min_size or height < min_size:
            skipped_tiny += 1
            continue
        if width * height > max_pixels:
            skipped_huge += 1
            continue
        filtered.append(row)

    print(
        "image row filtering:",
        f"kept={len(filtered)}",
        f"missing={skipped_missing}",
        f"invalid={skipped_invalid}",
        f"tiny={skipped_tiny}",
        f"huge={skipped_huge}",
    )
    return filtered


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.manifest)
    if args.image_encoder:
        rows = filter_image_rows(rows, min_size=args.min_image_size, max_pixels=args.max_image_pixels)
    ids = [row["id"] for row in rows]
    output = Path(args.output)
    payload: dict[str, object] = load_existing_payload(output, resume=args.resume)
    payload["ids"] = ids
    payload["group_ids"] = row_group_ids(rows)
    payload["manifest"] = str(args.manifest)
    metadata = dict(payload.get("metadata", {}))
    metadata["manifest"] = str(args.manifest)
    payload["metadata"] = metadata

    if args.image_encoder:
        if "image_embeddings" in payload:
            print("image_embeddings already present; skipping image extraction.")
        else:
            image_rows = [row for row in rows if row.get("image_path")]
            image_paths = [row["image_path"] for row in image_rows]
            image_encoder = ImageEncoder(
                args.image_encoder,
                device=args.device,
                trust_remote_code=args.trust_remote_code,
                dtype=args.image_dtype,
                quantization=args.image_quantization,
                attn_implementation=args.attn_implementation,
            )
            image_embeddings = image_encoder.encode_paths(image_paths, batch_size=args.batch_size)
            payload["image_ids"] = [row["id"] for row in image_rows]
            payload["image_group_ids"] = row_group_ids(image_rows)
            payload["image_embeddings"] = image_embeddings
            metadata["image_encoder"] = args.image_encoder
            metadata["image_dtype"] = args.image_dtype
            metadata["image_quantization"] = args.image_quantization
            save_payload(payload, output)

    if args.text_encoder:
        if "image_ids" in payload:
            image_id_set = set(payload["image_ids"])
            text_rows = [row for row in rows if row.get("text") and row["id"] in image_id_set]
        else:
            text_rows = [row for row in rows if row.get("text")]
        texts = [row["text"] for row in text_rows]
        text_encoder = TextEncoder(
            args.text_encoder,
            device=args.device,
            trust_remote_code=args.trust_remote_code,
            dtype=args.text_dtype,
            quantization=args.text_quantization,
            pooling=args.text_pooling,
            instruction=args.text_instruction,
            attn_implementation=args.attn_implementation,
        )
        text_embeddings = text_encoder.encode_texts(
            texts,
            batch_size=args.text_batch_size or args.batch_size,
            max_length=args.max_text_length,
            outer_chunk_size=args.text_outer_chunk_size,
        )
        payload["text_ids"] = [row["id"] for row in text_rows]
        payload["text_group_ids"] = row_group_ids(text_rows)
        payload["text_embeddings"] = text_embeddings
        metadata["text_encoder"] = args.text_encoder
        metadata["text_dtype"] = args.text_dtype
        metadata["text_quantization"] = args.text_quantization
        metadata["text_pooling"] = args.text_pooling
        metadata["max_text_length"] = args.max_text_length
        save_payload(payload, output)

    if not args.image_encoder and not args.text_encoder:
        save_payload(payload, output)


if __name__ == "__main__":
    main()
