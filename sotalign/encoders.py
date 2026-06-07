"""Frozen pretrained encoder wrappers for feature extraction."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F


def _require_transformers():
    try:
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
    except ImportError as error:
        raise ImportError(
            "Feature extraction requires transformers. Install the extraction extras with "
            "`pip install transformers pillow tqdm`."
        ) from error
    return AutoImageProcessor, AutoModel, AutoTokenizer


def _require_pillow():
    try:
        from PIL import Image
    except ImportError as error:
        raise ImportError("Image feature extraction requires Pillow. Install it with `pip install pillow`.") from error
    return Image


def choose_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(name: str | None, device: torch.device) -> torch.dtype | None:
    if name is None or name == "auto":
        if device.type == "cuda":
            return torch.float16
        return None
    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError("dtype must be one of: auto, float32, float16, bfloat16.")


def quantization_kwargs(mode: str, device: torch.device) -> dict:
    if mode == "none":
        return {}
    try:
        from transformers import BitsAndBytesConfig
    except ImportError as error:
        raise ImportError("Quantized loading requires transformers with BitsAndBytesConfig.") from error
    if mode == "8bit":
        return {
            "quantization_config": BitsAndBytesConfig(load_in_8bit=True),
            "device_map": {"": str(device)} if device.type == "cuda" else "auto",
        }
    if mode == "4bit":
        return {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            ),
            "device_map": {"": str(device)} if device.type == "cuda" else "auto",
        }
    raise ValueError("quantization must be one of: none, 8bit, 4bit.")


def _model_kwargs(
    *,
    dtype: torch.dtype | None,
    quantization: str,
    device: torch.device,
    attn_implementation: str | None = None,
) -> dict:
    kwargs = {
        "torch_dtype": dtype,
        **quantization_kwargs(quantization, device),
    }
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    return kwargs


class ImageEncoder:
    """Generic Hugging Face image encoder.

    For ViT-like encoders such as DINO, the default representation is the
    concatenation of the CLS token and mean patch token, matching the paper's
    implementation note.
    """

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "auto",
        trust_remote_code: bool = True,
        dtype: str | None = "auto",
        quantization: str = "none",
        attn_implementation: str | None = None,
    ) -> None:
        AutoImageProcessor, AutoModel, _ = _require_transformers()
        self.device = choose_device(device)
        torch_dtype = resolve_dtype(dtype, self.device)
        self.processor = AutoImageProcessor.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            **_model_kwargs(
                dtype=torch_dtype,
                quantization=quantization,
                device=self.device,
                attn_implementation=attn_implementation,
            ),
        )
        if quantization == "none":
            self.model = self.model.to(self.device)
        self.model.eval()
        self.num_register_tokens = int(getattr(self.model.config, "num_register_tokens", 0))
        self.Image = _require_pillow()

    @torch.no_grad()
    def encode_paths(self, image_paths: list[str | Path], *, batch_size: int = 32) -> torch.Tensor:
        embeddings: list[torch.Tensor] = []
        for start in range(0, len(image_paths), batch_size):
            paths = image_paths[start : start + batch_size]
            images = [self.Image.open(path).convert("RGB") for path in paths]
            inputs = self.processor(images=images, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            outputs = self.model(**inputs)
            embeddings.append(_image_output_to_embedding(outputs, num_register_tokens=self.num_register_tokens).cpu().float())
        return torch.cat(embeddings, dim=0)


class TextEncoder:
    """Generic Hugging Face text encoder.

    If the loaded model exposes an `encode` method, it is used directly. This
    supports models such as NV-Embed-v2. Otherwise, pooling is selected from
    the model family: Qwen3-Embedding uses last-token pooling; ordinary encoder
    models default to mean pooling.
    """

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "auto",
        trust_remote_code: bool = True,
        dtype: str | None = "auto",
        quantization: str = "none",
        pooling: str = "auto",
        instruction: str = "",
        attn_implementation: str | None = None,
    ) -> None:
        _, AutoModel, AutoTokenizer = _require_transformers()
        self.device = choose_device(device)
        torch_dtype = resolve_dtype(dtype, self.device)
        self.pooling = resolve_text_pooling(model_name, pooling)
        tokenizer_kwargs = {"trust_remote_code": trust_remote_code}
        if self.pooling == "last":
            tokenizer_kwargs["padding_side"] = "left"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            **_model_kwargs(
                dtype=torch_dtype,
                quantization=quantization,
                device=self.device,
                attn_implementation=attn_implementation,
            ),
        )
        if quantization == "none":
            self.model = self.model.to(self.device)
        self.model.eval()
        self.instruction = instruction

    @torch.no_grad()
    def encode_texts(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        max_length: int = 512,
        outer_chunk_size: int = 1024,
    ) -> torch.Tensor:
        if hasattr(self.model, "encode"):
            chunks: list[torch.Tensor] = []
            for start in range(0, len(texts), outer_chunk_size):
                batch_texts = texts[start : start + outer_chunk_size]
                embeddings = self.model.encode(
                    batch_texts,
                    instruction=self.instruction,
                    max_length=max_length,
                    batch_size=batch_size,
                )
                if not isinstance(embeddings, torch.Tensor):
                    embeddings = torch.as_tensor(embeddings)
                chunks.append(F.normalize(embeddings.detach().cpu().float(), dim=1))
                print(f"encoded texts: {min(start + outer_chunk_size, len(texts))}/{len(texts)}", flush=True)
            return torch.cat(chunks, dim=0)

        chunks: list[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            outputs = self.model(**inputs)
            token_embeddings = outputs.last_hidden_state
            if self.pooling == "last":
                pooled = last_token_pool(token_embeddings, inputs["attention_mask"])
            else:
                mask = inputs["attention_mask"].unsqueeze(-1).to(token_embeddings.dtype)
                pooled = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            chunks.append(F.normalize(pooled, dim=1).cpu())
        return torch.cat(chunks, dim=0)


def resolve_text_pooling(model_name: str, pooling: str) -> str:
    if pooling not in ("auto", "mean", "last"):
        raise ValueError("pooling must be one of: auto, mean, last.")
    if pooling != "auto":
        return pooling
    name = model_name.lower()
    if "qwen3-embedding" in name:
        return "last"
    return "mean"


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def _image_output_to_embedding(outputs, *, num_register_tokens: int = 0) -> torch.Tensor:
    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        tokens = outputs.last_hidden_state
        if tokens.shape[1] > 1:
            cls = tokens[:, 0]
            patch_start = min(1 + max(num_register_tokens, 0), tokens.shape[1] - 1)
            patch_mean = tokens[:, patch_start:].mean(dim=1)
            return F.normalize(torch.cat([cls, patch_mean], dim=1), dim=1)
        return F.normalize(tokens[:, 0], dim=1)
    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
        return F.normalize(outputs.pooler_output, dim=1)
    raise ValueError("Unsupported image model output: expected last_hidden_state or pooler_output.")
