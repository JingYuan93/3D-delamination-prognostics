"""Behavioral checks for the paper baseline; no training dataset is needed."""

import copy
import math

import pytest
import torch
from torch import nn

from paper_baseline.paper_losses import LOSS_NAMES, paper_loss
from paper_baseline.paper_model import PaperForecaster, PaperModelConfig


@pytest.fixture(autouse=True)
def _small_cpu_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def _model(**overrides):
    parameters = dict(
        feat_dim=8, n_layers=2, n_heads=2, dim_ff=16, max_seq_len=4,
        encoder_channels=(4, 8), dropout=0.0, temporal_chunk_size=13,
        checkpoint_transformer=False,
    )
    parameters.update(overrides)
    return PaperForecaster(PaperModelConfig(**parameters))


def _history(b=2, t=4, h=16, w=20):
    labels = torch.randint(0, 4, (b, t, h, w))
    states = torch.nn.functional.one_hot(labels, 4).permute(0, 1, 4, 2, 3).float()
    times = torch.linspace(0.0, 0.8, t).view(1, t, 1, 1, 1).expand(b, t, 1, h, w)
    return torch.cat((states, times), dim=2)


def test_default_architecture_and_full_resolution_output():
    config = PaperModelConfig()
    assert (config.feat_dim, config.n_layers, config.n_heads, config.dim_ff, config.max_seq_len) == (256, 2, 8, 1024, 10)
    assert config.encoder_channels == (64, 128)
    model = _model().eval()
    with torch.no_grad():
        output = model(_history(b=1, h=150, w=550), torch.tensor([[False, False, True, True]]))
    assert output.shape == (1, 4, 150, 550)
    assert torch.isfinite(output).all()


def test_padding_never_enters_batchnorm_and_has_no_gradient():
    torch.manual_seed(8)
    model = _model().train()
    alternative = copy.deepcopy(model)
    valid = torch.tensor([[False, False, True, True], [False, True, True, True]])
    clean = _history()
    changed = clean.clone()
    clean[~valid] = 0.0
    changed[~valid] = float("nan")
    clean.requires_grad_()
    output = model(clean, valid)
    output_other = alternative(changed, valid)
    assert torch.allclose(output, output_other, atol=1e-7, rtol=1e-6)
    for layer, other_layer in zip(model.modules(), alternative.modules()):
        if isinstance(layer, nn.BatchNorm2d):
            assert torch.equal(layer.running_mean, other_layer.running_mean)
            assert torch.equal(layer.running_var, other_layer.running_var)
            assert layer.num_batches_tracked == 1
    output.square().mean().backward()
    assert torch.count_nonzero(clean.grad[~valid]) == 0
    assert clean.grad[valid].abs().sum() > 0


def test_transformer_masks_padding_positions_and_returns_last_valid_frame():
    torch.manual_seed(17)
    model = _model().eval()
    # Trailing invalid slots deliberately exercise last-valid selection, too.
    valid = torch.tensor([[False, True, True, False]])
    seq = _history(b=1)
    with torch.no_grad():
        before = model(seq, valid)
        model.pos_embedding[[0, 3]] += torch.randn(2, 8) * 100.0
        after = model(seq, valid)
    assert torch.allclose(before, after, atol=1e-7, rtol=1e-6)


def test_cycle_condition_changes_prediction_and_receives_gradient():
    torch.manual_seed(24)
    model = _model().eval()
    valid = torch.ones(1, 4, dtype=torch.bool)
    early = _history(b=1)
    late = early.clone()
    early[:, -1, 4] = 0.1
    late[:, -1, 4] = 0.9
    early.requires_grad_()
    before = model(early, valid)
    after = model(late, valid)
    assert (before - after).abs().max() > 1e-7
    before[:, 3].sum().backward()
    assert early.grad[:, -1, 4].abs().sum() > 0


def test_checkpointed_spatial_chunks_preserve_outputs_and_gradients():
    torch.manual_seed(42)
    whole = _model(temporal_chunk_size=None).train()
    chunked = copy.deepcopy(whole)
    chunked.config.temporal_chunk_size = 7
    chunked.config.checkpoint_transformer = True
    valid = torch.tensor([[False, True, True, True], [True, True, True, True]])
    seq = _history()
    first = whole(seq, valid)
    second = chunked(seq, valid)
    assert torch.allclose(first, second, atol=2e-6, rtol=2e-5)
    first.square().mean().backward()
    second.square().mean().backward()
    for (name, parameter), (_, other) in zip(whole.named_parameters(), chunked.named_parameters()):
        assert parameter.grad is not None, name
        assert torch.isfinite(other.grad).all(), name
        assert torch.allclose(parameter.grad, other.grad, atol=2e-6, rtol=2e-4), name
    assert all(layer.num_batches_tracked == 1 for layer in chunked.modules() if isinstance(layer, nn.BatchNorm2d))
    whole.eval()
    chunked.eval()
    with torch.no_grad():
        assert torch.allclose(whole(seq, valid), chunked(seq, valid), atol=1e-7, rtol=1e-5)


def test_checkpoint_preserves_dropout_rng_during_recomputation():
    torch.manual_seed(223)
    base = _model(dropout=0.3, temporal_chunk_size=7).train()
    checked = copy.deepcopy(base)
    checked.config.checkpoint_transformer = True
    valid = torch.tensor([[False, False, True, True], [False, True, True, True]])
    seq = _history()
    seq[~valid] = float("nan")
    torch.manual_seed(991)
    output = base(seq, valid)
    output.square().mean().backward()
    torch.manual_seed(991)
    output_checked = checked(seq, valid)
    output_checked.square().mean().backward()
    assert torch.isfinite(output_checked).all()
    assert torch.allclose(output, output_checked, atol=1e-7, rtol=1e-6)
    for parameter, other in zip(base.parameters(), checked.parameters()):
        assert torch.allclose(parameter.grad, other.grad, atol=1e-7, rtol=1e-6)


def test_rejects_empty_history_and_invalid_mask():
    model = _model()
    seq = _history()
    with pytest.raises(ValueError, match="at least one valid"):
        model(seq, torch.tensor([[False] * 4, [True] * 4]))
    with pytest.raises(ValueError, match="valid_mask"):
        model(seq, torch.ones(2, 4))
    with pytest.raises(ValueError, match="valid_mask"):
        model(seq, torch.ones(2, 3, dtype=torch.bool))
    with pytest.raises(ValueError, match="max_seq_len"):
        model(_history(t=5), torch.ones(2, 5, dtype=torch.bool))


def test_ce_damage_weight_uses_target_and_full_pixel_mean():
    logits = torch.zeros(1, 4, 2, 2, requires_grad=True)
    background = torch.zeros(1, 2, 2, dtype=torch.long)
    target = torch.tensor([[[0, 1], [2, 3]]])
    losses = paper_loss(logits, target, background)
    assert losses["ce"].item() == pytest.approx(math.log(4) * (1 + 3 * 1.5) / 4)
    # Changing past damage must not change the target-derived CE weights.
    assert torch.equal(losses["ce"], paper_loss(logits, target, background + 3)["ce"])
    all_background = paper_loss(logits, background, background)["ce"]
    all_damage = paper_loss(logits, background + 1, background)["ce"]
    assert all_damage.item() == pytest.approx(1.5 * all_background.item())


def test_dice_and_jaccard_use_binary_damage_probability():
    target = torch.tensor([[[0, 1], [2, 3]]])
    logits = torch.zeros(1, 4, 2, 2)
    losses = paper_loss(logits, target, target)
    # Uniform four-class logits imply P(damage)=3/4, intersection=9/4.
    assert losses["dice"].item() == pytest.approx(1 - 4.5 / (6 + 1e-5), abs=1e-7)
    assert losses["jaccard"].item() == pytest.approx(1 - 2.25 / (3.75 + 1e-5), abs=1e-7)
    permuted = target.clone()
    permuted[target == 1] = 3
    permuted[target == 3] = 1
    changed = paper_loss(logits, permuted, target)
    assert torch.equal(losses["dice"], changed["dice"])
    assert torch.equal(losses["jaccard"], changed["jaccard"])


def test_severity_prior_has_correct_gradient_direction():
    logits = torch.zeros(1, 4, 1, 1, requires_grad=True)
    target = torch.tensor([[[3]]])
    loss = paper_loss(logits, target, target)["severity"]
    assert loss.item() == pytest.approx(1.5)
    loss.backward()
    # Gradient descent raises the high-severity logit and lowers background.
    assert logits.grad[0, 3, 0, 0] < 0
    assert logits.grad[0, 0, 0, 0] > 0
    assert paper_loss(logits, target, torch.zeros_like(target))["severity"].item() == 0.0


def test_expand_prior_dilates_horizontally_with_nonzero_gradient():
    logits = torch.zeros(1, 4, 3, 5, requires_grad=True)
    target = torch.zeros(1, 3, 5, dtype=torch.long)
    target[0, 1, 2] = 1
    expansion = paper_loss(logits, target, target)["expand"]
    assert expansion.item() == pytest.approx(3 * 0.25 / 15)
    expansion.backward()
    nonzero = logits.grad.abs().sum(dim=1) > 0
    expected = torch.zeros_like(nonzero)
    expected[0, 1, 1:4] = True
    assert torch.equal(nonzero, expected)
    assert torch.all(logits.grad[0, 0, 1, 1:4] > 0)
    assert torch.all(logits.grad[0, 1:, 1, 1:4] < 0)


def test_all_losses_are_finite_and_differentiable_with_explicit_ablation_weights():
    torch.manual_seed(9)
    logits = torch.randn(2, 4, 3, 5, requires_grad=True)
    target = torch.randint(0, 4, (2, 3, 5))
    previous = torch.full_like(target, 3)
    losses = paper_loss(logits, target, previous)
    assert set(losses) == {"total", *LOSS_NAMES}
    assert torch.allclose(losses["total"], sum(losses[name] for name in LOSS_NAMES))
    for name in LOSS_NAMES:
        gradient = torch.autograd.grad(losses[name], logits, retain_graph=True)[0]
        assert torch.isfinite(gradient).all(), name
        assert gradient.abs().sum() > 0, name
    weights = {name: 0 for name in LOSS_NAMES}
    weights["severity"] = 2
    ablation = paper_loss(logits, target, previous, weights)
    assert torch.equal(ablation["total"], 2 * losses["severity"])
    with pytest.raises(ValueError, match="unknown"):
        paper_loss(logits, target, previous, {"depth": 1})


def test_loss_promotes_half_logits_to_fp32():
    logits = torch.zeros(1, 4, 2, 2, dtype=torch.float16, requires_grad=True)
    target = torch.ones(1, 2, 2, dtype=torch.long)
    losses = paper_loss(logits, target, target)
    assert all(value.dtype == torch.float32 for value in losses.values())
    losses["total"].backward()
    assert torch.isfinite(logits.grad).all()


def test_loss_batch_mean_matches_microbatch_accumulation():
    torch.manual_seed(14)
    batch_logits = torch.randn(2, 4, 3, 5, requires_grad=True)
    micro_logits = batch_logits.detach().clone().requires_grad_()
    target = torch.zeros(2, 3, 5, dtype=torch.long)
    target[0, 1, 2] = 1
    target[1] = 3
    last = torch.full_like(target, 2)
    batch_losses = paper_loss(batch_logits, target, last)
    micro_losses = [paper_loss(micro_logits[i:i + 1], target[i:i + 1], last[i:i + 1]) for i in range(2)]
    for name in ("total",) + LOSS_NAMES:
        assert torch.allclose(batch_losses[name], sum(item[name] for item in micro_losses) / 2, atol=1e-7)
    batch_losses["total"].backward()
    for item in micro_losses:
        (item["total"] / 2).backward()
    assert torch.allclose(batch_logits.grad, micro_logits.grad, atol=1e-7, rtol=1e-6)
