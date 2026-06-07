"""Prepare Conceptual Captions 3M manifests.

This downloads the official TSV files and writes JSONL manifests. Image
downloading is optionally delegated to `img2dataset`, which is the practical
tool for large URL datasets.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sotalign.manifests import read_cc3m_tsv, write_cc3m_header_tsv, write_jsonl


CC3M_TRAIN_URL = "https://storage.googleapis.com/gcc-data/Train/GCC-training.tsv"
CC3M_VAL_URL = "https://storage.googleapis.com/gcc-data/Validation/GCC-1.1.0-Validation.tsv"
HF_DATASET = "google-research-datasets/conceptual_captions"
HF_CONFIG = "unlabeled"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Output directory, e.g. data/raw/cc3m.")
    parser.add_argument(
        "--source",
        choices=("auto", "official", "huggingface"),
        default="auto",
        help="Metadata source. `auto` tries official TSV URLs, then Hugging Face.",
    )
    parser.add_argument("--hf-dataset", default=HF_DATASET, help="Hugging Face dataset ID used by --source huggingface.")
    parser.add_argument("--hf-config", default=HF_CONFIG, help="Hugging Face dataset config.")
    parser.add_argument("--download-images", action="store_true", help="Run img2dataset after preparing TSV files.")
    parser.add_argument("--processes", type=int, default=16)
    parser.add_argument("--threads", type=int, default=64)
    return parser.parse_args()


def download(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        print(f"exists: {output}")
        return
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, output)


def download_official(train_tsv: Path, val_tsv: Path) -> bool:
    try:
        download(CC3M_TRAIN_URL, train_tsv)
        download(CC3M_VAL_URL, val_tsv)
        return True
    except urllib.error.HTTPError as error:
        if error.code == 403:
            print("official CC3M TSV URL returned HTTP 403 Forbidden.")
            return False
        raise


def write_huggingface_tsv(dataset_id: str, config: str, train_tsv: Path, val_tsv: Path) -> None:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise ImportError(
            "Hugging Face fallback requires `datasets`. Install with `pip install datasets` "
            "or reinstall this project with `pip install -e \".[download]\"`."
        ) from error

    train_tsv.parent.mkdir(parents=True, exist_ok=True)
    print(f"loading Hugging Face dataset: {dataset_id} ({config})")
    dataset = load_dataset(dataset_id, config)
    split_map = {"train": train_tsv, "validation": val_tsv, "valid": val_tsv}

    for split_name, output in split_map.items():
        if split_name not in dataset or output.exists():
            continue
        print(f"writing {split_name} TSV: {output}")
        with open(output, "w", encoding="utf-8", newline="") as handle:
            for row in dataset[split_name]:
                caption = row.get("caption")
                image_url = row.get("image_url")
                if caption and image_url:
                    handle.write(f"{caption}\t{image_url}\n")

    if not train_tsv.exists():
        raise FileNotFoundError(f"Could not create train TSV from Hugging Face dataset {dataset_id}.")
    if not val_tsv.exists():
        print("warning: validation split not found; continuing with train TSV only.")


def run_img2dataset(tsv_path: Path, output_folder: Path, processes: int, threads: int) -> None:
    command = [
        "img2dataset",
        "--url_list",
        str(tsv_path),
        "--input_format",
        "tsv",
        "--url_col",
        "image_url",
        "--caption_col",
        "caption",
        "--output_folder",
        str(output_folder),
        "--output_format",
        "files",
        "--processes_count",
        str(processes),
        "--thread_count",
        str(threads),
        "--resize_mode",
        "no",
    ]
    print("running:", " ".join(command))
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    root = Path(args.output)
    train_tsv = root / "GCC-training.tsv"
    val_tsv = root / "GCC-validation.tsv"

    if args.source == "official":
        if not download_official(train_tsv, val_tsv):
            raise RuntimeError("Official CC3M URLs returned HTTP 403. Retry with `--source huggingface`.")
    elif args.source == "huggingface":
        write_huggingface_tsv(args.hf_dataset, args.hf_config, train_tsv, val_tsv)
    else:
        if not download_official(train_tsv, val_tsv):
            print("falling back to Hugging Face metadata mirror.")
            write_huggingface_tsv(args.hf_dataset, args.hf_config, train_tsv, val_tsv)

    train_rows = read_cc3m_tsv(train_tsv, split="train")
    val_rows = read_cc3m_tsv(val_tsv, split="val") if val_tsv.exists() else []
    write_jsonl(train_rows, root / "train_manifest.jsonl")
    if val_rows:
        write_jsonl(val_rows, root / "val_manifest.jsonl")

    train_header_tsv = root / "train_img2dataset.tsv"
    val_header_tsv = root / "val_img2dataset.tsv"
    write_cc3m_header_tsv(train_rows, train_header_tsv)
    if val_rows:
        write_cc3m_header_tsv(val_rows, val_header_tsv)

    if args.download_images:
        run_img2dataset(train_header_tsv, root / "images" / "train", args.processes, args.threads)
        if val_rows:
            run_img2dataset(val_header_tsv, root / "images" / "val", args.processes, args.threads)

    print(f"wrote manifests under {root}")


if __name__ == "__main__":
    main()
