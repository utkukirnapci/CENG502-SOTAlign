import torch
import torch.nn.functional as F

from sotalign import (
    SOTAlignConfig,
    SOTAligner,
    cca_alignment,
    deduplicate_embeddings_by_group,
    klot_divergence,
    procrustes_alignment,
    retrieval_recalls,
    sinkhorn_plan,
)
from sotalign.encoders import last_token_pool, resolve_text_pooling
from scripts.build_embedding_bundle import _paired_sample_indices


def test_torch_sinkhorn_plan_has_uniform_probability_marginals():
    torch.manual_seed(5)
    affinity = torch.randn(8, 8)
    plan = sinkhorn_plan(affinity, epsilon=0.1, iterations=200)

    assert torch.all(plan >= 0)
    torch.testing.assert_close(plan.sum(dim=0), torch.full((8,), 1 / 8), atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(plan.sum(dim=1), torch.full((8,), 1 / 8), atol=5e-3, rtol=5e-3)


def test_torch_linear_teachers_produce_requested_dimension():
    torch.manual_seed(2)
    latent = torch.randn(20, 4)
    a = latent @ torch.randn(4, 7)
    b = latent @ torch.randn(4, 6)

    procrustes = procrustes_alignment(a, b, shared_dim=3)
    cca = cca_alignment(a, b, shared_dim=3, regularization=0.1)

    assert procrustes.transform_image(a).shape == (20, 3)
    assert procrustes.transform_text(b).shape == (20, 3)
    assert cca.transform_image(a).shape == (20, 3)
    assert cca.transform_text(b).shape == (20, 3)


def test_torch_klot_backward_uses_explicit_gradient():
    torch.manual_seed(6)
    affinity = torch.randn(5, 5, requires_grad=True)
    target = torch.randn(5, 5)
    loss = klot_divergence(affinity, target, epsilon=0.2, target_epsilon=0.15, iterations=200)
    loss.backward()

    with torch.no_grad():
        expected = (sinkhorn_plan(affinity, 0.2, iterations=200) - sinkhorn_plan(target, 0.15, iterations=200)) / 0.2
    torch.testing.assert_close(affinity.grad, expected, atol=1e-5, rtol=1e-5)


def test_siglip_loss_matches_paper_scaling():
    model = SOTAligner(image_dim=2, text_dim=2, shared_dim=2, config=SOTAlignConfig(device="cpu"))
    affinity = torch.tensor([[1.0, -0.5], [0.25, 0.75]])
    labels = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    logits = model.logit_scale * affinity + model.logit_bias

    torch.testing.assert_close(model._siglip_loss(affinity), F.softplus(-labels * logits).sum() / affinity.shape[0])


def test_paired_sample_indices_returns_common_ids_for_separate_sources():
    generator = torch.Generator().manual_seed(0)
    image_payload = {"image_ids": ["a", "b", "c"], "image_embeddings": torch.randn(3, 2)}
    text_payload = {"text_ids": ["c", "a", "b"], "text_embeddings": torch.randn(3, 2)}

    image_indices, text_indices, common_count, pair_ids = _paired_sample_indices(image_payload, text_payload, 3, 0, generator)

    assert common_count == 3
    assert sorted(pair_ids) == ["a", "b", "c"]
    for image_index, text_index, pair_id in zip(image_indices.tolist(), text_indices.tolist(), pair_ids):
        assert image_payload["image_ids"][image_index] == pair_id
        assert text_payload["text_ids"][text_index] == pair_id


def test_torch_sotalign_fit_runs_and_encodes():
    torch.manual_seed(7)
    latent_dim = 5
    image_dim = 8
    text_dim = 9
    image_map = torch.randn(latent_dim, image_dim)
    text_map = torch.randn(latent_dim, text_dim)
    paired = torch.randn(24, latent_dim)
    unpaired_i = torch.randn(40, latent_dim)
    unpaired_t = torch.randn(40, latent_dim)

    a = paired @ image_map
    b = paired @ text_map
    x = unpaired_i @ image_map
    y = unpaired_t @ text_map

    model = SOTAligner(
        image_dim=image_dim,
        text_dim=text_dim,
        shared_dim=4,
        config=SOTAlignConfig(steps=5, batch_size=12, sinkhorn_iterations=30, log_every=1, device="cpu"),
    )
    history = model.fit_embeddings(a, b, x, y)

    assert len(history.total_loss) == 5
    assert model.encode_image(a).shape == (24, 4)
    assert model.encode_text(b).shape == (24, 4)


def test_sotalign_paper_batch_budget():
    model = SOTAligner(
        image_dim=8,
        text_dim=9,
        shared_dim=4,
        config=SOTAlignConfig(batch_size=32768, paired_batch_size=10000, device="cpu"),
    )

    paired_batch = model._paired_batch_size(100000)
    unpaired_batch = model._unpaired_batch_size(500000, 500000, paired_batch)

    assert paired_batch == 10000
    assert unpaired_batch == 22768


def test_retrieval_recalls():
    embeddings = torch.eye(6)
    recalls = retrieval_recalls(embeddings, embeddings, ks=(1, 3))

    assert recalls["i2t_r@1"] == 1.0
    assert recalls["t2i_r@1"] == 1.0
    assert recalls["i2t_r@3"] == 1.0


def test_qwen_pooling_uses_last_non_padding_token():
    assert resolve_text_pooling("Qwen/Qwen3-Embedding-0.6B", "auto") == "last"
    assert resolve_text_pooling("some/bert-model", "auto") == "mean"

    hidden = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    right_padding_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    pooled = last_token_pool(hidden, right_padding_mask)

    torch.testing.assert_close(pooled[0], hidden[0, 2])
    torch.testing.assert_close(pooled[1], hidden[1, 1])


def test_deduplicate_embeddings_by_group_keeps_first_row():
    embeddings = torch.arange(5 * 2, dtype=torch.float32).reshape(5, 2)
    deduped, group_ids = deduplicate_embeddings_by_group(embeddings, ["a", "b", "a", "c", "b"])

    assert group_ids == ["a", "b", "c"]
    torch.testing.assert_close(deduped, embeddings[[0, 1, 3]])
