import json

import numpy as np
import pytest

from paper_baseline.paper_metrics import paper_metrics, summarize


def test_hand_computable_ordinal_and_class_metrics():
    truth = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.uint8)
    pred = np.array([[0, 1, 1, 3], [1, 0, 3, 3]], dtype=np.uint8)
    scores = paper_metrics(pred, truth)
    assert scores["ordinal_mae"] == pytest.approx(4 / 8)
    assert scores["cra"] == pytest.approx(5 / 6)
    assert scores["class_f1_1"] == pytest.approx(2 / 5)
    assert scores["class_f1_2"] == 0
    assert scores["class_f1_3"] == pytest.approx(4 / 5)
    assert scores["damage_f1"] == pytest.approx(2 / 5)
    assert scores["class_iou_1"] == pytest.approx(1 / 4)
    assert scores["class_iou_2"] == 0
    assert scores["class_iou_3"] == pytest.approx(2 / 3)
    assert scores["damage_dice"] == pytest.approx(5 / 6)
    assert scores["damage_iou"] == pytest.approx(5 / 7)
    assert scores["area_fraction_mae"] == 0
    assert scores["class_area_fraction_error_2"] == pytest.approx(1 / 4)
    assert scores["class_area_fraction_mae"] == pytest.approx(1 / 8)
    assert scores["class_truth_support_2"] == 2
    assert scores["class_pred_support_2"] == 0
    assert scores["class_tp_3"] == 2
    assert scores["n_damage_classes_with_truth"] == 3
    assert scores["n_damage_classes_with_joint_support"] == 3
    json.dumps(scores, allow_nan=False)
    assert all(type(value) in (bool, int, float) for value in scores.values())


def test_internal_grade_error_visible_when_binary_area_is_perfect():
    truth = np.array([[0, 1, 2, 3]])
    pred = np.array([[0, 3, 1, 2]])
    scores = paper_metrics(pred, truth)
    assert scores["damage_dice"] == 1
    assert scores["damage_iou"] == 1
    assert scores["area_fraction_mae"] == 0
    assert scores["class_area_fraction_mae"] == 0
    assert scores["damage_f1"] == 0
    assert scores["ordinal_mae"] == 1
    assert scores["cra"] == pytest.approx(2 / 3)


def test_background_does_not_inflate_damage_f1():
    truth = np.array([[1, 2, 3]])
    pred = np.array([[1, 0, 3]])
    small = paper_metrics(pred, truth)
    large = paper_metrics(np.pad(pred, ((0, 99), (0, 97))),
                          np.pad(truth, ((0, 99), (0, 97))))
    assert small["damage_f1"] == large["damage_f1"] == pytest.approx(2 / 3)
    assert large["cra"] > small["cra"]
    all_missed = paper_metrics(np.zeros((100, 100)), np.pad(truth, ((0, 99), (0, 97))))
    assert all_missed["damage_f1"] == 0
    assert all_missed["damage_dice"] == 0
    assert all_missed["cra"] > 0.99


def test_ordinal_errors_penalize_wrong_grade_distance():
    truth = np.array([[3]], dtype=np.uint8)
    near = paper_metrics(np.array([[2]], dtype=np.uint8), truth)
    far = paper_metrics(np.array([[0]], dtype=np.uint8), truth)
    assert near["cra"] == pytest.approx(2 / 3)
    assert far["cra"] == 0
    assert near["ordinal_mae"] == 1
    assert far["ordinal_mae"] == 3


def test_fixed_three_class_macro_and_absent_support_convention():
    scores = paper_metrics(np.array([[0, 1]]), np.array([[0, 1]]))
    assert scores["damage_f1"] == pytest.approx(1 / 3)
    assert scores["missing_class_support_2"] is True
    assert scores["undefined_class_f1_2"] is True
    assert scores["class_f1_2"] == scores["class_iou_2"] == 0
    false_positive = paper_metrics(np.array([[0, 2]]), np.array([[0, 0]]))
    assert false_positive["missing_class_support_2"] is True
    assert false_positive["undefined_class_f1_2"] is False
    assert false_positive["class_pred_support_2"] == 1
    empty = paper_metrics(np.zeros((2, 3)), np.zeros((2, 3)))
    assert empty["cra"] == 1
    assert empty["damage_f1"] == empty["damage_dice"] == empty["damage_iou"] == 0
    assert empty["undefined_damage_overlap"] is True
    assert empty["n_damage_classes_with_truth"] == 0


@pytest.mark.parametrize("bad", [np.array([[4]]), np.array([[-1]]),
                                     np.array([[1.5]]), np.array([[np.nan]]),
                                     np.array([[np.inf]]), np.zeros((0, 0)),
                                     np.array([1]), np.array([["1"]])])
def test_invalid_labels_rejected(bad):
    with pytest.raises(ValueError):
        paper_metrics(bad, bad)


def test_different_shapes_rejected():
    with pytest.raises(ValueError, match="identical shapes"):
        paper_metrics(np.zeros((2, 2)), np.zeros((1, 4)))


def row(specimen, origin, target, score, seed=0, **extra):
    return dict(method="paper", specimen=specimen, seed=seed,
                origin_cycle=origin, target_cycle=target,
                metrics={"cra": score}, **extra)


def test_summary_valid_pairs_and_equal_specimen_weight():
    rows = [row("a", 0, 100, 0.0), row("a", 0, 200, 0.0),
            row("a", 100, 200, 0.0), row("b", 0, 100, 1.0),
            {"valid": False}, row("a", 100, 100, 0), row("a", 200, 100, 0)]
    summary = summarize(rows)
    assert summary["n_input_rows"] == 7
    assert summary["n_valid_pairs"] == 4
    assert summary["n_excluded_rows"] == 3
    assert summary["by_method"][0]["metrics"]["cra"] == 0.5
    assert summary["by_seed"][0]["metrics"]["cra"] == 0.5
    a = summary["by_fold_seed"][0]
    assert a["n_pairs"] == 3
    assert a["n_origins"] == 2
    assert a["n_targets"] == 2  # the repeated future scan is not a new specimen
    assert summary["by_method"][0]["n_specimens"] == 2
    assert summary["independent_unit"] == "specimen"
    json.dumps(summary, allow_nan=False)


def test_summary_equal_seed_weight_within_specimen_and_horizons():
    rows = [row("a", 0, 100, 0.0, seed=0, horizon_step=1),
            row("a", 0, 200, 0.0, seed=0, horizon_step=2),
            row("a", 0, 100, 1.0, seed=1, horizon_step=1),
            row("b", 0, 100, 1.0, seed=0, horizon_step=1)]
    summary = summarize(rows)
    assert summary["by_specimen"][0]["metrics"]["cra"] == 0.5
    assert summary["by_method"][0]["metrics"]["cra"] == 0.75
    buckets = {entry["horizon_step"]: entry for entry in summary["by_horizon"]}
    assert buckets[1]["metrics"]["cra"] == 0.75
    assert buckets[1]["n_specimens"] == 2
    assert buckets[2]["metrics"]["cra"] == 0
    assert buckets[2]["n_specimens"] == 1


def test_summary_flat_metrics_fold_alias_and_support_counts():
    metrics = paper_metrics(np.array([[0, 1]]), np.array([[0, 1]]))
    summary = summarize([dict(method="paper", fold=1, seed=42,
                              origin_cycle=0, target_cycle=100, **metrics)])
    fold = summary["by_fold_seed"][0]
    assert fold["specimen"] == fold["fold"] == 1
    assert fold["metrics"]["damage_f1"] == pytest.approx(1 / 3)
    assert fold["missing_truth_support_pairs"] == {"1": 0, "2": 1, "3": 1}
    assert fold["undefined_class_f1_pairs"] == {"1": 0, "2": 1, "3": 1}


def test_summary_rejects_duplicate_and_nonfinite_valid_scores():
    good = row("a", 0, 100, 1)
    with pytest.raises(ValueError, match="duplicate"):
        summarize([good, good])
    with pytest.raises(ValueError, match="nonfinite"):
        summarize([row("a", 0, 100, np.nan)])
    with pytest.raises(ValueError, match="same metric keys"):
        summarize([good, dict(row("a", 0, 200, 1), metrics={"damage_f1": 1})])


def test_empty_summary_contains_no_fabricated_scores():
    summary = summarize([])
    assert summary["n_valid_pairs"] == 0
    assert summary["by_method"] == summary["by_fold_seed"] == summary["by_horizon"] == []
