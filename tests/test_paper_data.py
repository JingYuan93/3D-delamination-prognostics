from dataclasses import replace
import hashlib
from pathlib import Path
import pickle

import numpy as np
import pytest

from paper_baseline.paper_data import (PaperDataset, Specimen, audit_specimens,
                             leave_one_specimen_out, load_specimens, make_sequence)


REFERENCE_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def original_specimens():
    if not (REFERENCE_ROOT / "feature_map+reconstruction").is_dir():
        pytest.skip("Original research labels are not present in this checkout")
    return load_specimens(REFERENCE_ROOT)


def _synthetic_specimen(name="Exp 1"):
    labels = np.zeros((4, 2, 3), dtype=np.uint8)
    labels[:, 0, 0] = [0, 1, 2, 3]
    return Specimen(name, np.array([0, 500, 1000, 100000], dtype=np.int64),
                    labels, Path("synthetic.npy"), "synthetic")


def _write_fixture(root, first=None):
    for ident in (1, 2, 3, 4, 7):
        folder = root / "feature_map+reconstruction" / f"Exp {ident}_550x150_processed"
        folder.mkdir(parents=True, exist_ok=True)
        values = {"500": np.ones((2, 3), np.int32), "0": np.zeros((2, 3), np.int32)}
        if ident == 1 and first is not None:
            values = first
        np.save(folder / f"labels_Exp {ident}_550x150.npy", values)


def test_original_frames_windows_folds_and_class_counts(original_specimens):
    specimens = original_specimens
    assert [s.name for s in specimens] == ["Exp 1", "Exp 2", "Exp 3", "Exp 4", "Exp 7"]
    assert [len(s.cycles) for s in specimens] == [12, 10, 10, 10, 11]
    assert sum(len(s.cycles) for s in specimens) == 53
    dataset = PaperDataset(specimens)
    assert len(dataset) == 48
    assert [len(PaperDataset([s for s in specimens if s.name in fold["train_names"]]))
            for fold in leave_one_specimen_out(specimens)] == [37, 39, 39, 39, 38]
    for specimen in specimens:
        assert specimen.labels.shape[1:] == (150, 550)
        assert specimen.labels.dtype == np.uint8
        assert specimen.cycles.dtype == np.int64
        assert not specimen.labels.flags.writeable
        assert not specimen.cycles.flags.writeable
        assert specimen.sha256 == hashlib.sha256(specimen.source_path.read_bytes()).hexdigest()
    report = audit_specimens(specimens)
    assert report["frames"] == 53 and report["windows"] == 48
    assert report["class_counts"] == [3869397, 255737, 229613, 17753]
    assert report["planned_endpoint"] == 100000
    assert "preprocessing" in report["limitations"][0]
    for fold in report["folds"]:
        assert len(fold["train_names"]) == 4
        assert fold["test_name"] not in fold["train_names"]


def test_original_exp1_cycle_assignment_is_preserved(original_specimens):
    specimen = original_specimens[0]
    assert specimen.cycles[:2].tolist() == [0, 50]
    assert np.bincount(specimen.labels[0].ravel(), minlength=4).tolist() == [76135, 4235, 2130, 0]
    assert np.bincount(specimen.labels[1].ravel(), minlength=4).tolist() == [73860, 3552, 5006, 82]


def test_history_padding_target_condition_and_truncation():
    specimen = _synthetic_specimen()
    seq, valid = make_sequence(specimen.labels[:3], specimen.cycles[:3], 17500, max_seq_len=5)
    assert seq.dtype == np.float32 and valid.dtype == np.bool_
    assert seq.shape == (5, 5, 2, 3)
    assert valid.tolist() == [False, False, True, True, True]
    assert np.count_nonzero(seq[:2]) == 0
    np.testing.assert_array_equal(seq[2:, :4].sum(axis=1), 1)
    np.testing.assert_array_equal(seq[2:, :4].argmax(axis=1), specimen.labels[:3])
    np.testing.assert_allclose(seq[2:, 4, 0, 0], [0, .005, .175])
    later, later_valid = make_sequence(specimen.labels[:3], specimen.cycles[:3], 50000, max_seq_len=5)
    np.testing.assert_array_equal(seq[:, :4], later[:, :4])
    np.testing.assert_array_equal(seq[:-1, 4], later[:-1, 4])
    np.testing.assert_array_equal(valid, later_valid)
    assert later[-1, 4, 0, 0] == np.float32(.5)
    trimmed, valid = make_sequence(specimen.labels[:3], specimen.cycles[:3], 17500, max_seq_len=2)
    np.testing.assert_array_equal(trimmed[:, :4].argmax(axis=1), specimen.labels[1:3])
    assert valid.all()
    np.testing.assert_allclose(trimmed[:, 4, 0, 0], [.005, .175])


def test_future_labels_and_future_endpoint_do_not_change_input():
    specimen = _synthetic_specimen()
    original = PaperDataset([specimen])[0]
    changed_labels = specimen.labels.copy()
    changed_labels[1:] = 3
    changed_cycles = specimen.cycles.copy()
    changed_cycles[-1] = 75000
    changed = PaperDataset([replace(specimen, labels=changed_labels, cycles=changed_cycles)])[0]
    np.testing.assert_array_equal(original["seq"], changed["seq"])
    np.testing.assert_array_equal(original["valid_mask"], changed["valid_mask"])
    np.testing.assert_array_equal(original["last_labels"], changed["last_labels"])
    assert not np.array_equal(original["target"], changed["target"])
    assert original["origin_cycle"] == 0 and original["target_cycle"] == 500
    assert original["seq"][-1, 4, 0, 0] == np.float32(.005)
    assert original["target"].dtype == original["last_labels"].dtype == np.int64


@pytest.mark.parametrize("cycles,target", [([0, 0], 500), ([500, 0], 1000),
                                           ([-1, 0], 500), ([0, .5], 500),
                                           ([0, 500], 500), ([0, 500], 499),
                                           ([0, 500], 100001)])
def test_invalid_cycles_and_prediction_horizons_are_rejected(cycles, target):
    with pytest.raises(ValueError):
        make_sequence(np.zeros((2, 2, 3), np.uint8), cycles, target)


@pytest.mark.parametrize("labels", [np.full((2, 2, 3), 4, np.int32),
                                    np.full((2, 2, 3), -1, np.int32),
                                    np.zeros((2, 2, 3), np.float32),
                                    np.zeros((0, 2, 3), np.uint8)])
def test_invalid_severity_labels_are_rejected(labels):
    with pytest.raises(ValueError):
        make_sequence(labels, [0, 500], 1000)


def test_loader_numeric_sort_shape_and_hash(tmp_path):
    _write_fixture(tmp_path)
    specimens = load_specimens(tmp_path, expected_shape=(2, 3))
    assert specimens[0].cycles.tolist() == [0, 500]
    assert np.all(specimens[0].labels[0] == 0)
    assert len(specimens[0].sha256) == 64
    with pytest.raises(ValueError, match="shape"):
        load_specimens(tmp_path)


class _ForbiddenObject:
    def __reduce__(self):
        return eval, ("'not an allowed label array'",)


def test_restricted_loader_rejects_non_numpy_globals(tmp_path):
    _write_fixture(tmp_path, first={"0": _ForbiddenObject()})
    with pytest.raises(pickle.UnpicklingError, match="Forbidden pickle global"):
        load_specimens(tmp_path, expected_shape=(2, 3))


@pytest.mark.parametrize("records,error", [
    ({"0": np.zeros((2, 3), np.int32), "00": np.ones((2, 3), np.int32)}, "Duplicate"),
    ({"-1": np.zeros((2, 3), np.int32), "500": np.ones((2, 3), np.int32)}, "nonnegative"),
    ({"0": np.full((2, 3), 256, np.int32), "500": np.ones((2, 3), np.int32)}, "Labels"),
    ({"0": np.zeros((2, 3), np.float32), "500": np.ones((2, 3), np.int32)}, "Labels"),
])
def test_loader_rejects_bad_labels_before_uint8_conversion(tmp_path, records, error):
    _write_fixture(tmp_path, first=records)
    with pytest.raises(ValueError, match=error):
        load_specimens(tmp_path, expected_shape=(2, 3))
