"""Run SOTAlign on synthetic embeddings."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sotalign import SOTAlignConfig, SOTAligner


def make_problem(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    latent_dim = 16
    image_dim = 24
    text_dim = 20
    num_pairs = 64
    num_unpaired = 256
    num_test = 128

    image_map = torch.randn(latent_dim, image_dim, generator=generator)
    text_map = torch.randn(latent_dim, text_dim, generator=generator)

    def image_embed(z: torch.Tensor) -> torch.Tensor:
        return z @ image_map + 0.05 * torch.randn(z.shape[0], image_dim, generator=generator)

    def text_embed(z: torch.Tensor) -> torch.Tensor:
        return z @ text_map + 0.05 * torch.randn(z.shape[0], text_dim, generator=generator)

    paired = torch.randn(num_pairs, latent_dim, generator=generator)
    image_latent = torch.randn(num_unpaired, latent_dim, generator=generator)
    text_latent = torch.randn(num_unpaired, latent_dim, generator=generator)
    test = torch.randn(num_test, latent_dim, generator=generator)
    return image_embed(paired), text_embed(paired), image_embed(image_latent), text_embed(text_latent), image_embed(test), text_embed(test)


def recall_at_1(image_z: torch.Tensor, text_z: torch.Tensor) -> tuple[float, float]:
    affinity = image_z @ text_z.T
    targets = torch.arange(affinity.shape[0], device=affinity.device)
    i2t = (affinity.argmax(dim=1) == targets).float().mean().item()
    t2i = (affinity.argmax(dim=0) == targets).float().mean().item()
    return i2t, t2i


def main() -> None:
    a, b, x, y, test_images, test_texts = make_problem()
    model = SOTAligner(
        image_dim=a.shape[1],
        text_dim=b.shape[1],
        shared_dim=12,
        config=SOTAlignConfig(steps=300, batch_size=64, learning_rate=1e-4, alpha=1e-4, log_every=100),
    )
    history = model.fit_embeddings(a, b, x, y)
    with torch.no_grad():
        i2t, t2i = recall_at_1(model.encode_image(test_images), model.encode_text(test_texts))

    print(f"device: {model.device_}")
    print(f"final loss: {history.total_loss[-1]:.4f}")
    print(f"I2T R@1: {i2t:.3f}")
    print(f"T2I R@1: {t2i:.3f}")


if __name__ == "__main__":
    main()
