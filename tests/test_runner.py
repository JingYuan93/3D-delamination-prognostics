"""Causal and portable-runner checks; deterministic toys, no research training."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from dataclasses import asdict

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from paper_baseline import runner
from paper_baseline.paper_data import Specimen, make_sequence
from paper_baseline.paper_model import PaperForecaster, PaperModelConfig


ROOT = Path(__file__).resolve().parents[1]


class CausalToy(torch.nn.Module):
    """Expose feedback and the requested target cycle in the returned classes."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, seq, valid_mask):
        self.inputs.append((seq.detach().clone(), valid_mask.detach().clone()))
        last = seq[:, -1, :4].argmax(dim=1)
        increment = 1 + (seq[:, -1, 4] >= 0.5).long()
        predicted = (last + increment) % 4
        return F.one_hot(predicted, num_classes=4).permute(0, 3, 1, 2).float()


@pytest.fixture
def cfg():
    return {"max_seq_len": 2, "cycle_scale": 100000, "height": 2, "width": 3}


def specimen(name="Exp 1", future_value=0, digest="original"):
    labels = np.full((3, 2, 3), future_value, dtype=np.uint8)
    labels[0] = 0
    return Specimen(name, np.array([0, 10000, 20000]), labels,
                    Path("toy.npy"), digest)


def test_recursive_prediction_uses_its_previous_output_and_preserves_history(cfg):
    model = CausalToy()
    history = np.zeros((1, 2, 3), dtype=np.uint8)
    result = runner.rollout(model, history, [0], [10000, 20000, 30000], cfg)
    assert result[:, 0, 0].tolist() == [1, 2, 3]
    assert not model.training
    assert np.array_equal(history, np.zeros_like(history))
    assert len(model.inputs) == 3
    first, first_valid = model.inputs[0]
    assert first_valid.tolist() == [[False, True]]
    assert first[0, -1, 4, 0, 0].item() == pytest.approx(0.1)
    second, second_valid = model.inputs[1]
    assert second_valid.tolist() == [[True, True]]
    assert second[0, -1, :4, 0, 0].argmax().item() == 1
    assert second[0, -1, 4, 0, 0].item() == pytest.approx(0.2)
    third, _ = model.inputs[2]
    assert third[0, :, :4, 0, 0].argmax(dim=1).tolist() == [1, 2]
    assert third[0, 0, 4, 0, 0].item() == pytest.approx(0.1)
    assert third[0, -1, 4, 0, 0].item() == pytest.approx(0.3)


def test_requested_future_time_changes_actual_model_input_and_prediction(cfg):
    history = np.zeros((1, 2, 3), dtype=np.uint8)
    near = runner.rollout(CausalToy(), history, [0], [10000], cfg)
    far = runner.rollout(CausalToy(), history, [0], [60000], cfg)
    assert np.all(near == 1)
    assert np.all(far == 2)


def test_future_truth_affects_scores_but_not_recursive_predictions(cfg):
    a, b = specimen(future_value=0), specimen(future_value=3)
    model_a, model_b = CausalToy(), CausalToy()
    rows_a, arrays_a = runner.evaluate_specimen(model_a, a, cfg, "cpu", 7, 1, origin_limit=1)
    rows_b, arrays_b = runner.evaluate_specimen(model_b, b, cfg, "cpu", 7, 1, origin_limit=1)
    np.testing.assert_array_equal(arrays_a["labels"], arrays_b["labels"])
    assert [row["cra"] for row in rows_a] != [row["cra"] for row in rows_b]
    for (seq_a, mask_a), (seq_b, mask_b) in zip(model_a.inputs, model_b.inputs):
        assert torch.equal(seq_a, seq_b)
        assert torch.equal(mask_a, mask_b)


def test_predicted_decrease_is_retained_without_hard_maximum(cfg):
    history = np.full((1, 2, 3), 3, dtype=np.uint8)
    prediction = runner.rollout(CausalToy(), history, [0], [10000], cfg)
    assert np.all(prediction == 0)


@pytest.mark.parametrize("history_cycles,future_cycles", [
    ([0], [0]), ([0], [10000, 10000]), ([0], [20000, 10000]),
    ([0], [100001]), ([0], [10000.5]), ([0.5], [10000]), ([False], [10000]),
])
def test_rollout_rejects_invalid_cycles(cfg, history_cycles, future_cycles):
    with pytest.raises(ValueError):
        runner.rollout(CausalToy(), np.zeros((1, 2, 3), dtype=np.uint8),
                       history_cycles, future_cycles, cfg)


@pytest.mark.parametrize("labels", [np.full((1, 2, 3), 256), np.full((1, 2, 3), 1.5)])
def test_rollout_validates_labels_before_casting(cfg, labels):
    with pytest.raises(ValueError):
        runner.rollout(CausalToy(), labels, [0], [10000], cfg)


def test_evaluation_scores_only_valid_origin_target_combinations(cfg):
    rows, arrays = runner.evaluate_specimen(CausalToy(), specimen(), cfg, "cpu", 7, 1)
    assert [(r["origin_cycle"], r["target_cycle"]) for r in rows] == [
        (0, 10000), (0, 20000), (10000, 20000)]
    assert [r["horizon_step"] for r in rows] == [1, 2, 1]
    assert arrays["labels"].shape == (3, 2, 3)
    assert arrays["origin_cycles"].tolist() == [0, 0, 10000]
    assert arrays["target_cycles"].tolist() == [10000, 20000, 20000]
    summary = runner.summarize(rows)
    assert summary["n_valid_pairs"] == 3
    assert summary["by_fold_seed"][0]["n_targets"] == 2
    assert summary["by_method"][0]["n_specimens"] == 1


def test_checkpoint_rejects_nonheldout_specimen_and_changed_labels(cfg):
    held_out = specimen()
    checkpoint = {"config": cfg,
                  "fold": {"test_name": "Exp 1", "train_names": ["Exp 2"]},
                  "data_sha256": {"Exp 1": held_out.sha256, "Exp 2": "original"}}
    with pytest.raises(ValueError):
        runner.checked_specimen(checkpoint, [held_out, specimen(name="Exp 2")], "Exp 2")
    with pytest.raises(ValueError):
        runner.checked_specimen(checkpoint, [specimen(digest="changed")])
    assert runner.checked_specimen(checkpoint, [held_out]) is held_out


def test_prediction_command_uses_only_history_and_exports_raw_classes(monkeypatch, tmp_path, cfg):
    held_out = specimen(future_value=3)
    model = CausalToy()
    checkpoint = {"config": cfg, "scope": "functional_check",
                  "fold": {"test_name": "Exp 1", "train_names": ["Exp 2"]},
                  "data_sha256": {"Exp 1": held_out.sha256}}
    checkpoint_path = tmp_path / "mock_checkpoint.pt"
    checkpoint_path.write_bytes(b"mock checkpoint: loader is replaced for the test")
    monkeypatch.setattr(runner, "load_checkpoint", lambda *args: (model, checkpoint))
    monkeypatch.setattr(runner, "load_data", lambda config: [held_out])
    args = SimpleNamespace(checkpoint=str(checkpoint_path), device="cpu", specimen="Exp 1",
                           origin=0, targets=[10000, 20000], output=str(tmp_path / "prediction"))
    runner.predict(cfg, args)
    with np.load(tmp_path / "prediction/predictions.npz", allow_pickle=False) as arrays:
        assert arrays["labels"][:, 0, 0].tolist() == [1, 2]
        assert arrays["target_cycles"].tolist() == [10000, 20000]
        assert arrays["history_cycles"].tolist() == [0]
    assert model.inputs[1][0][0, -1, :4, 0, 0].argmax().item() == 1
    metadata = json.loads((tmp_path / "prediction/metadata.json").read_text(encoding="utf-8"))
    assert metadata["future_truth_used_as_input"] is False
    assert metadata["planned_endpoint"] == 100000
    assert (tmp_path / "prediction/severity_10000.png").is_file()


def test_import_does_not_require_workspace_or_clip(tmp_path):
    code = """
import importlib.abc
import sys
class BlockWorkspaceAndCLIP(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'delam', 'clip', 'open_clip', 'transformers'}:
            raise RuntimeError('Unexpected external model dependency: ' + fullname)
sys.meta_path.insert(0, BlockWorkspaceAndCLIP())
sys.path.insert(0, sys.argv[1])
from paper_baseline import runner
assert callable(runner.rollout)
print('standalone-import-ok')
"""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT / "prognostics")],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "standalone-import-ok" in result.stdout


def test_training_excludes_heldout_labels_and_evaluates_only_after_fixed_epochs(monkeypatch, tmp_path, cfg):
    """Use a single scalar, not the research model, to check the real train loop."""
    held_out = specimen(future_value=3)
    train_spec = Specimen("Exp 2", np.arange(6, dtype=np.int64) * 1000,
                          np.ones((6, 2, 3), dtype=np.uint8), Path("toy_train.npy"), "trainhash")
    run_cfg = dict(cfg, version=runner.VERSION, epochs=2, batch_size=4,
                   micro_batch_size=2, seed=7, learning_rate=0.1,
                   output_root=str(tmp_path), loss_weights={},
                   model={"feat_dim": 4, "n_heads": 1, "n_layers": 1,
                          "dim_ff": 8, "max_seq_len": 2, "encoder_channels": [2, 4]})
    gradients, evaluation_calls = [], []

    class ScalarToy(torch.nn.Module):
        def __init__(self, model_config):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, seq, valid):
            return self.weight.expand(seq.shape[0], 4, *seq.shape[-2:])

    class RecordingSGD(torch.optim.SGD):
        def step(self, closure=None):
            gradients.append(self.param_groups[0]["params"][0].grad.item())
            return super().step(closure)

    def scalar_loss(logits, target, last_labels, weights):
        assert torch.all(target == 1)  # Test specimen has grade 3, never train on it.
        value = ((logits[:, 0] - target.float()) ** 2).mean()
        return {"total": value, "ce": value}

    def evaluate_after_training(model, test, config, device, seed, fold, origin_limit=None):
        assert len(gradients) == 4  # Both complete epochs precede test evaluation.
        assert test.name == "Exp 1"
        evaluation_calls.append(test.name)
        prediction = np.zeros((2, 3), dtype=np.uint8)
        record = runner.score_row(prediction, test.labels[1], specimen=test.name,
                                  origin=0, target=10000, step=1, method="paper",
                                  seed=seed, fold=fold)
        return [record], {"labels": prediction[None], "origin_cycles": np.array([0]),
                          "target_cycles": np.array([10000])}

    monkeypatch.setattr(runner, "load_data", lambda config: [held_out, train_spec])
    monkeypatch.setattr(runner, "source_snapshot", lambda out, config: {"toy": "sourcehash"})
    monkeypatch.setattr(runner, "PaperForecaster", ScalarToy)
    monkeypatch.setattr(runner, "paper_loss", scalar_loss)
    monkeypatch.setattr(torch.optim, "Adam", RecordingSGD)
    monkeypatch.setattr(runner, "evaluate_specimen", evaluate_after_training)
    args = SimpleNamespace(epochs=2, micro_batch_size=2, max_train_batches=None,
                           eval_origins=None, seeds=["7"], folds=[1], device="cpu",
                           output=str(tmp_path / "toy"), skip_evaluation=False)
    result = runner.train(run_cfg, args)
    assert gradients == pytest.approx([-2.0, -1.6, -1.28, -1.024])
    assert evaluation_calls == ["Exp 1"]
    history = json.loads((tmp_path / "toy" / "training_history.json").read_text(encoding="utf-8"))
    assert [row["epoch"] for row in history] == [1, 2]
    assert [row["training_examples"] for row in history] == [5, 5]
    provenance = json.loads((tmp_path / "toy" / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["status"] == "complete"
    assert provenance["checkpoint_selection"] == "fixed_final_epoch_without_test_selection"
    assert result["status"] == "complete"
    restored, checkpoint = runner.load_checkpoint(tmp_path / "toy" / "fold1_seed7.pt")
    assert restored.weight.item() == pytest.approx(0.5904)
    assert checkpoint["epochs"] == 2
    assert checkpoint["fold"] == {"test_name": "Exp 1", "train_names": ["Exp 2"]}
    saved = json.loads((tmp_path / "toy" / "results.json").read_text(encoding="utf-8"))
    assert saved["n_valid_pairs"] == 1


def test_cli_audit_resolves_default_config_and_data_from_external_cwd(tmp_path):
    output = tmp_path / "audit.json"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-E", "-s", str(ROOT / "prognostics/U-Tprognostic.py"),
         "audit", "--output", str(output)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["frames"] == 53
    assert report["windows"] == 48
    assert report["planned_endpoint"] == 100000
    assert len(report["folds"]) == 5
    assert Path(report["config"]["data_root"]).relative_to(ROOT).parts
    for fold in report["folds"]:
        assert len(fold["train_names"]) == 4
        assert fold["test_name"] not in fold["train_names"]


def test_twenty_seed_range_is_explicit_and_duplicate_seeds_rejected():
    assert runner.parse_seeds(["0:20"]) == list(range(20))
    with pytest.raises(ValueError):
        runner.parse_seeds(["0:20", "7"])


def test_real_model_checkpoint_roundtrip_preserves_predictions(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(121)
    config = PaperModelConfig(feat_dim=8, n_layers=1, n_heads=2, dim_ff=16,
                              max_seq_len=2, encoder_channels=(4, 8), dropout=0.0,
                              temporal_chunk_size=7, checkpoint_transformer=False)
    model = PaperForecaster(config).eval()
    history = np.zeros((1, 12, 16), dtype=np.uint8)
    history[:, 3:9, 4:12] = 2
    seq, valid = make_sequence(history, [0], 10000, max_seq_len=2)
    seq_tensor, valid_tensor = torch.from_numpy(seq[None]), torch.from_numpy(valid[None])
    with torch.no_grad():
        expected = model(seq_tensor, valid_tensor)
    checkpoint = dict(
        version=runner.VERSION, state_dict=model.state_dict(), model_config=asdict(config),
        config={"height": 12, "width": 16, "cycle_scale": 100000, "max_seq_len": 2},
        fold={"test_name": "Exp 1", "train_names": ["Exp 2", "Exp 3", "Exp 4", "Exp 7"]},
        fold_number=1, seed=121, epochs=0, scope="functional_check",
        data_sha256={"Exp 1": "toy_hash"}, source_sha256={"runner.py": "toy_source_hash"},
        physical_batch_size=1, effective_batch_size=4)
    path = tmp_path / "real_model.pt"
    torch.save(checkpoint, path)
    restored, saved = runner.load_checkpoint(path, device="cpu")
    assert not restored.training
    assert saved["config"] == checkpoint["config"]
    assert saved["fold"] == checkpoint["fold"]
    with torch.no_grad():
        actual = restored(seq_tensor, valid_tensor)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_seed_statistics_use_fold_seed_means_and_sample_sd():
    rows = [
        dict(method="paper", specimen="Exp 1", fold=1, seed=0,
             origin_cycle=0, target_cycle=10000, cra=0.0),
        dict(method="paper", specimen="Exp 1", fold=1, seed=0,
             origin_cycle=0, target_cycle=20000, cra=0.0),
        dict(method="paper", specimen="Exp 1", fold=1, seed=1,
             origin_cycle=0, target_cycle=10000, cra=1.0),
        dict(method="paper", specimen="Exp 2", fold=2, seed=0,
             origin_cycle=0, target_cycle=10000, cra=0.4),
    ]
    stats = {row["specimen"]: row for row in runner.summarize_runs(rows)["seed_statistics"]}
    assert stats["Exp 1"]["n_seeds"] == 2
    assert stats["Exp 1"]["metrics"]["cra"]["mean"] == pytest.approx(0.5)
    assert stats["Exp 1"]["metrics"]["cra"]["sample_sd"] == pytest.approx(np.sqrt(0.5))
    assert stats["Exp 2"]["n_seeds"] == 1
    assert stats["Exp 2"]["metrics"]["cra"]["sample_sd"] is None
