"""Four-grade paper metrics and specimen-balanced forecast summaries.

Labels 0..3 are ordered attenuation-severity grades. CRA follows paper Eq. 10
over *all* pixels, without ROI weighting. Absent damage classes retain their
place in the fixed three-class macro F1 and score zero. Empty binary damage
masks also score zero for Dice/IoU; support flags distinguish absence from
failed detection. No epsilon changes a nonempty class's hand-computable score.
"""

from collections import defaultdict
from collections.abc import Mapping
import math

import numpy as np


_SCORE_KEYS = {
    "cra", "ordinal_mae", "damage_f1", "damage_dice", "damage_iou",
    "area_fraction_mae", "class_area_fraction_mae",
    "pred_damage_fraction", "true_damage_fraction",
}
for _class in range(4):
    _SCORE_KEYS.update({
        f"class_area_fraction_error_{_class}",
        f"class_pred_fraction_{_class}", f"class_true_fraction_{_class}",
    })
    if _class:
        _SCORE_KEYS.update({f"class_f1_{_class}", f"class_iou_{_class}"})


def _label_map(value, name):
    array = np.asarray(value)
    if array.ndim != 2 or not array.size:
        raise ValueError(f"{name} must be a nonempty 2D label map")
    if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite numeric labels")
    if ((array < 0) | (array > 3) | (array != np.floor(array))).any():
        raise ValueError(f"{name} labels must be integers in 0..3")
    return array.astype(np.int64, copy=False)


def paper_metrics(pred, truth):
    """Return JSON-native scalar metrics for a pair of 2D ordinal maps.

    ``area_fraction_mae`` is the absolute difference in *total damage* area
    fractions. ``class_area_fraction_mae`` averages the four per-class area
    fraction errors; these measure different errors when damage grades swap.
    ``missing_class_support_c`` means no truth pixels of class c, whereas
    ``undefined_class_f1_c`` means neither map contains c (zero denominator).
    """
    pred = _label_map(pred, "pred")
    truth = _label_map(truth, "truth")
    if pred.shape != truth.shape:
        raise ValueError("pred and truth must have identical shapes")
    size = int(truth.size)
    ordinal_mae = float(np.abs(pred - truth).mean())
    pred_damage, true_damage = pred > 0, truth > 0
    damage_pred = int(pred_damage.sum())
    damage_true = int(true_damage.sum())
    damage_tp = int((pred_damage & true_damage).sum())
    damage_denom = damage_pred + damage_true
    damage_union = damage_denom - damage_tp
    result = {
        "n_pixels": size,
        "cra": float(1.0 - ordinal_mae / 3.0),
        "ordinal_mae": ordinal_mae,
        "damage_dice": float(2 * damage_tp / damage_denom) if damage_denom else 0.0,
        "damage_iou": float(damage_tp / damage_union) if damage_union else 0.0,
        "pred_damage_fraction": float(damage_pred / size),
        "true_damage_fraction": float(damage_true / size),
        "area_fraction_mae": float(abs(damage_pred - damage_true) / size),
        "damage_truth_support": damage_true,
        "damage_pred_support": damage_pred,
        "damage_tp": damage_tp,
        "undefined_damage_overlap": not bool(damage_denom),
    }
    for c in range(4):
        pred_c, truth_c = pred == c, truth == c
        n_pred, n_true = int(pred_c.sum()), int(truth_c.sum())
        tp = int((pred_c & truth_c).sum())
        denominator = n_pred + n_true
        union = denominator - tp
        result.update({
            f"class_truth_support_{c}": n_true,
            f"class_pred_support_{c}": n_pred,
            f"class_tp_{c}": tp,
            f"class_pred_fraction_{c}": float(n_pred / size),
            f"class_true_fraction_{c}": float(n_true / size),
            f"class_area_fraction_error_{c}": float(abs(n_pred - n_true) / size),
            f"missing_class_support_{c}": n_true == 0,
        })
        if c:
            result[f"class_f1_{c}"] = float(2 * tp / denominator) if denominator else 0.0
            result[f"class_iou_{c}"] = float(tp / union) if union else 0.0
            result[f"undefined_class_f1_{c}"] = denominator == 0
    result["damage_f1"] = float(sum(result[f"class_f1_{c}"] for c in (1, 2, 3)) / 3)
    result["class_area_fraction_mae"] = float(
        sum(result[f"class_area_fraction_error_{c}"] for c in range(4)) / 4
    )
    result["n_damage_classes_with_truth"] = int(sum(
        result[f"class_truth_support_{c}"] > 0 for c in (1, 2, 3)
    ))
    result["n_damage_classes_with_joint_support"] = int(sum(
        not result[f"undefined_class_f1_{c}"] for c in (1, 2, 3)
    ))
    return result


def _identifier(value, field):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"{field} must be a string or integer")
    return value


def _cycle(value, field):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field} must be finite and nonnegative")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be finite and nonnegative") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and nonnegative")
    return int(value) if value.is_integer() else value


def _average(records):
    """Average already comparable metric dictionaries, without pooling pixels."""
    keys = set(records[0])
    if any(set(row) != keys for row in records[1:]):
        raise ValueError("valid rows in a summary must provide the same metric keys")
    return {key: float(sum(row[key] for row in records) / len(records))
            for key in sorted(keys)}


def _ordered_groups(rows, key_fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in key_fields)].append(row)
    return sorted(groups.items(), key=lambda item: tuple(str(v) for v in item[0]))


def _fold_summaries(rows):
    result = []
    fields = ("method", "fold", "specimen", "seed")
    for key, members in _ordered_groups(rows, fields):
        entry = dict(zip(fields, key))
        entry.update({
            "n_pairs": len(members),
            "n_origins": len({row["origin_cycle"] for row in members}),
            "n_targets": len({row["target_cycle"] for row in members}),
            "metrics": _average([row["metrics"] for row in members]),
            "missing_truth_support_pairs": {
                str(c): sum(row["support"].get(f"missing_class_support_{c}", False)
                            for row in members) for c in (1, 2, 3)
            },
            "undefined_class_f1_pairs": {
                str(c): sum(row["support"].get(f"undefined_class_f1_{c}", False)
                            for row in members) for c in (1, 2, 3)
            },
        })
        result.append(entry)
    return result


def _macro_summaries(folds):
    specimens = []
    for key, members in _ordered_groups(folds, ("method", "specimen")):
        specimens.append({
            "method": key[0], "specimen": key[1],
            "n_seeds": len({row["seed"] for row in members}),
            "n_pairs": sum(row["n_pairs"] for row in members),
            "metrics": _average([row["metrics"] for row in members]),
        })
    seeds = []
    for key, members in _ordered_groups(folds, ("method", "seed")):
        seeds.append({
            "method": key[0], "seed": key[1],
            "n_specimens": len(members),
            "n_pairs": sum(row["n_pairs"] for row in members),
            "metrics": _average([row["metrics"] for row in members]),
        })
    methods = []
    for key, members in _ordered_groups(specimens, ("method",)):
        method_folds = [row for row in folds if row["method"] == key[0]]
        methods.append({
            "method": key[0], "n_specimens": len(members),
            "n_seeds": len({row["seed"] for row in method_folds}),
            "n_pairs": sum(row["n_pairs"] for row in members),
            "metrics": _average([row["metrics"] for row in members]),
        })
    return specimens, seeds, methods


def summarize(rows):
    """Summarize valid origin-target pairs, then seeds and specimens equally.

    Rows require method, seed, origin_cycle, target_cycle and specimen (or fold).
    Optional fold defaults to specimen. Scores may be flat or under ``metrics``.
    ``valid=False`` and target<=origin entries are excluded before reading scores;
    absent matrix cells should be omitted or explicitly marked invalid, never
    filled with a score of zero. Duplicate method/specimen/seed/origin/target
    pairs raise rather than quietly overweighting observations.

    ``by_fold_seed`` averages valid pairs within a specimen and run.
    ``by_specimen`` then averages seed runs; ``by_method`` averages specimens.
    ``by_seed`` separately gives the specimen macro mean for each seed. Optional
    positive integer ``horizon_step`` (also ``horizon_steps``) produces the same
    hierarchy within each horizon. Cycles are not assumed equally spaced.

    Pair counts describe forecasts, not independent experimental samples.
    Repeated future scans are counted once in n_targets within each fold/seed;
    no pixel/pair-level confidence interval or significance test is computed.
    """
    normalized, seen, fold_assignment = [], set(), {}
    n_input = 0
    for raw in rows:
        n_input += 1
        if not isinstance(raw, Mapping):
            raise ValueError("each row must be a mapping")
        if not raw.get("valid", True):
            continue
        origin = _cycle(raw["origin_cycle"], "origin_cycle")
        target = _cycle(raw["target_cycle"], "target_cycle")
        if target <= origin:
            continue
        specimen = raw.get("specimen", raw.get("fold"))
        row = {
            "method": _identifier(raw["method"], "method"),
            "specimen": _identifier(specimen, "specimen"),
            "fold": _identifier(raw.get("fold", specimen), "fold"),
            "seed": _identifier(raw["seed"], "seed"),
            "origin_cycle": origin, "target_cycle": target,
        }
        fold_key = (row["method"], row["specimen"])
        if fold_key in fold_assignment and fold_assignment[fold_key] != row["fold"]:
            raise ValueError("a specimen must use one fold identifier within a method")
        fold_assignment[fold_key] = row["fold"]
        pair_key = tuple(row[k] for k in ("method", "specimen", "seed", "origin_cycle", "target_cycle"))
        if pair_key in seen:
            raise ValueError("duplicate forecast origin-target pair")
        seen.add(pair_key)
        scores = raw.get("metrics", raw)
        if not isinstance(scores, Mapping):
            raise ValueError("metrics must be a mapping for a valid forecast")
        row["metrics"] = {}
        for name in _SCORE_KEYS.intersection(scores):
            value = float(scores[name])
            if not math.isfinite(value):
                raise ValueError(f"nonfinite metric {name} in valid forecast")
            row["metrics"][name] = value
        if not row["metrics"]:
            raise ValueError("valid forecast has no recognized metrics")
        row["support"] = {
            name: bool(value) for name, value in scores.items()
            if name.startswith(("missing_class_support_", "undefined_class_f1_"))
        }
        horizon = raw.get("horizon_step", raw.get("horizon_steps"))
        if horizon is not None:
            horizon = _cycle(horizon, "horizon_step")
            if not isinstance(horizon, int) or horizon <= 0:
                raise ValueError("horizon_step must be a positive integer")
            row["horizon_step"] = horizon
        normalized.append(row)
    folds = _fold_summaries(normalized)
    specimens, seeds, methods = _macro_summaries(folds)
    by_horizon = []
    horizon_rows = [row for row in normalized if "horizon_step" in row]
    for (horizon,), members in _ordered_groups(horizon_rows, ("horizon_step",)):
        _, _, horizon_methods = _macro_summaries(_fold_summaries(members))
        for entry in horizon_methods:
            entry["horizon_step"] = horizon
            by_horizon.append(entry)
    return {
        "protocol": "valid pairs -> specimen/seed means -> seed means within specimen -> specimen macro mean",
        "independent_unit": "specimen",
        "empty_class_f1": 0.0,
        "n_input_rows": n_input,
        "n_valid_pairs": len(normalized),
        "n_excluded_rows": n_input - len(normalized),
        "by_fold_seed": folds,
        "by_specimen": specimens,
        "by_seed": seeds,
        "by_method": methods,
        "by_horizon": by_horizon,
    }
