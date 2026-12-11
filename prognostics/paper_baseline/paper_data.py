"""Original four-level severity labels and causal windows for the paper baseline.

No raw-image colour conversion is performed here: its original preprocessing
script was not supplied. Cycles and labels retain the original NPY assignment,
including Exp 1 at cycles 0 and 50. The planned endpoint is a normalization
constant, not an observed failure time or a maximum inferred from future data.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import pickle
import pickletools
import re
from typing import Sequence

import numpy as np


SPECIMEN_IDS = (1, 2, 3, 4, 7)
PLANNED_ENDPOINT = 100000
CLASS_DB_GROUPS = ((0, -2, -4, -6), (-8, -10, -12, -14),
                   (-16, -18, -20, -22), "below -22 dB")


@dataclass(frozen=True)
class Specimen:
    name: str
    cycles: np.ndarray
    labels: np.ndarray
    source_path: Path
    sha256: str


class _NumpyUnpickler(pickle.Unpickler):
    """Permit only the constructors needed by these NumPy dictionary files."""

    def find_class(self, module, name):
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy._core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Forbidden pickle global: {module}.{name}")
        return allowed[(module, name)]

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("Persistent pickle references are forbidden")


def _read_label_dict(raw: bytes):
    stream = io.BytesIO(raw)
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"Unsupported NPY version: {version}")
    if shape != () or dtype != np.dtype(object):
        raise ValueError("Expected a scalar object NPY containing a label dictionary")
    payload = stream.read()
    # Extension opcodes could bypass find_class through the process-wide cache.
    for opcode, _, _ in pickletools.genops(payload):
        if opcode.name in {"EXT1", "EXT2", "EXT4", "PERSID", "BINPERSID"}:
            raise pickle.UnpicklingError(f"Forbidden pickle opcode: {opcode.name}")
    body = io.BytesIO(payload)
    value = _NumpyUnpickler(body).load()
    if body.read():
        raise ValueError("Unexpected trailing data after NPY pickle")
    if type(value) is not np.ndarray or value.shape != () or value.dtype != np.dtype(object):
        raise ValueError("Expected a scalar object ndarray")
    result = value.item()
    if type(result) is not dict or not result:
        raise ValueError("Expected a nonempty label dictionary")
    return result


def _cycle_number(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a nonnegative integer")
    if isinstance(value, str):
        if not re.fullmatch(r"[0-9]+", value):
            raise ValueError(f"{name} must be a nonnegative integer")
        value = int(value)
    elif isinstance(value, (int, np.integer)):
        value = int(value)
    else:
        raise ValueError(f"{name} must be a nonnegative integer")
    if not 0 <= value <= np.iinfo(np.int64).max:
        raise ValueError(f"{name} is outside nonnegative int64 range")
    return value


def _validate_history(labels, cycles):
    labels = np.asarray(labels)
    cycles = np.asarray(cycles)
    if labels.ndim != 3 or min(labels.shape) < 1:
        raise ValueError("Labels must have nonempty shape [frames, height, width]")
    if labels.dtype.kind not in "iu" or np.any(labels > 3) or np.any(labels < 0):
        raise ValueError("Labels must be integers in {0, 1, 2, 3}")
    if cycles.ndim != 1 or len(cycles) != len(labels) or cycles.dtype.kind not in "iu":
        raise ValueError("Cycles must be a one-dimensional integer array matching frames")
    if np.any(cycles < 0) or np.any(cycles > np.iinfo(np.int64).max):
        raise ValueError("Cycles must fit nonnegative int64")
    cycles = cycles.astype(np.int64, copy=False)
    if np.any(cycles[1:] <= cycles[:-1]):
        raise ValueError("Cycles must be strictly increasing")
    return labels, cycles


def load_specimens(data_root, expected_shape=(150, 550)) -> list[Specimen]:
    """Read Exp 1, 2, 3, 4, 7 from the original feature-map directory.

    ``data_root`` can be the extracted project or its
    ``feature_map+reconstruction`` directory. Labels are never resized here.
    Returned arrays are read-only, and SHA-256 covers the original NPY bytes.
    """
    root = Path(data_root).resolve()
    if (root / "feature_map+reconstruction").is_dir():
        root = root / "feature_map+reconstruction"
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {root}")
    expected_shape = tuple(expected_shape)
    if len(expected_shape) != 2 or any(not isinstance(v, int) or v < 1 for v in expected_shape):
        raise ValueError("expected_shape must contain positive integer height and width")
    paths = {}
    for path in sorted(root.rglob("labels_Exp *_550x150.npy")):
        match = re.fullmatch(r"labels_Exp ([0-9]+)_550x150\.npy", path.name)
        if not match:
            raise ValueError(f"Unexpected label filename: {path.name}")
        ident = int(match.group(1))
        if ident not in SPECIMEN_IDS or ident in paths:
            raise ValueError(f"Unexpected or duplicate specimen Exp {ident}: {path}")
        paths[ident] = path
    missing = set(SPECIMEN_IDS) - paths.keys()
    if missing:
        raise FileNotFoundError(f"Missing original label files for Exp {sorted(missing)}")
    specimens = []
    for ident in SPECIMEN_IDS:
        path = paths[ident]
        raw = path.read_bytes()
        records = _read_label_dict(raw)
        by_cycle = {}
        for key, labels in records.items():
            cycle = _cycle_number(key, f"Cycle in {path.name}")
            if cycle in by_cycle:
                raise ValueError(f"Duplicate numeric cycle {cycle} in {path}")
            if type(labels) is not np.ndarray or labels.shape != expected_shape:
                raise ValueError(f"Expected label shape {expected_shape} at cycle {cycle}: {path}")
            # Validate before uint8 conversion so invalid values cannot wrap.
            _validate_history(labels[None], np.array([cycle], dtype=np.int64))
            by_cycle[cycle] = labels
        cycles = np.array(sorted(by_cycle), dtype=np.int64)
        labels = np.stack([by_cycle[int(c)] for c in cycles]).astype(np.uint8)
        _validate_history(labels, cycles)
        if len(cycles) < 2:
            raise ValueError(f"At least two inspections are required: {path}")
        labels.setflags(write=False)
        cycles.setflags(write=False)
        specimens.append(Specimen(f"Exp {ident}", cycles, labels, path,
                                  hashlib.sha256(raw).hexdigest()))
    return specimens


def make_sequence(labels, cycles, target_cycle, max_seq_len=10,
                  cycle_scale=PLANNED_ENDPOINT):
    """Encode only visible history into [T,5,H,W], with left zero padding.

    Channels 0..3 are one-hot severity labels. Channel 4 is inspection cycle /
    the fixed planned endpoint; the final valid frame instead carries the
    requested target cycle, as in the paper's target-time conditioning.
    ``cycle_scale`` is also the planned upper prediction bound.
    """
    labels, cycles = _validate_history(labels, cycles)
    max_seq_len = _cycle_number(max_seq_len, "max_seq_len")
    cycle_scale = _cycle_number(cycle_scale, "cycle_scale")
    target_cycle = _cycle_number(target_cycle, "target_cycle")
    if max_seq_len < 1 or cycle_scale < 1:
        raise ValueError("max_seq_len and cycle_scale must be positive")
    if not int(cycles[-1]) < target_cycle <= cycle_scale:
        raise ValueError("Target cycle must follow all history and not exceed the planned endpoint")
    length = min(len(labels), max_seq_len)
    height, width = labels.shape[1:]
    seq = np.zeros((max_seq_len, 5, height, width), dtype=np.float32)
    valid = np.zeros(max_seq_len, dtype=bool)
    visible = labels[-length:]
    for label in range(4):
        seq[-length:, label] = visible == label
    seq[-length:, 4] = (cycles[-length:].astype(np.float32) / cycle_scale)[:, None, None]
    seq[-1, 4] = np.float32(target_cycle / cycle_scale)
    valid[-length:] = True
    return seq, valid


class PaperDataset:
    """All T-1 one-step forecast windows, including padded early histories.

    This follows the Dataset protocol without importing torch. A PyTorch
    DataLoader's default collation converts the returned arrays to tensors.
    """

    def __init__(self, specimens: Sequence[Specimen], max_seq_len=10,
                 cycle_scale=PLANNED_ENDPOINT):
        self.specimens = list(specimens)
        self.max_seq_len = _cycle_number(max_seq_len, "max_seq_len")
        self.cycle_scale = _cycle_number(cycle_scale, "cycle_scale")
        if self.max_seq_len < 1 or self.cycle_scale < 1:
            raise ValueError("max_seq_len and cycle_scale must be positive")
        if len({s.name for s in self.specimens}) != len(self.specimens):
            raise ValueError("Specimen names must be unique")
        self.windows = []
        shapes = set()
        for index, specimen in enumerate(self.specimens):
            labels, cycles = _validate_history(specimen.labels, specimen.cycles)
            shapes.add(labels.shape[1:])
            if cycles[-1] > self.cycle_scale:
                raise ValueError("Observed cycle exceeds the fixed planned endpoint")
            self.windows.extend((index, target) for target in range(1, len(cycles)))
        if len(shapes) > 1:
            raise ValueError("All specimens must use the same spatial shape")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        specimen_index, target = self.windows[index]
        specimen = self.specimens[specimen_index]
        seq, valid = make_sequence(specimen.labels[:target], specimen.cycles[:target],
                                   int(specimen.cycles[target]), self.max_seq_len,
                                   self.cycle_scale)
        return {
            "seq": seq,
            "valid_mask": valid,
            "target": specimen.labels[target].astype(np.int64),
            "last_labels": specimen.labels[target - 1].astype(np.int64),
            "specimen": specimen.name,
            "origin_cycle": int(specimen.cycles[target - 1]),
            "target_cycle": int(specimen.cycles[target]),
        }


def leave_one_specimen_out(specimens: Sequence[Specimen]):
    names = [s.name for s in specimens]
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("At least two uniquely named specimens are required")
    return [{"train_names": [name for name in names if name != test], "test_name": test}
            for test in names]


def audit_specimens(specimens: Sequence[Specimen], max_seq_len=10,
                    cycle_scale=PLANNED_ENDPOINT):
    """Return a JSON-serializable audit; do not write or modify any data."""
    dataset = PaperDataset(specimens, max_seq_len=max_seq_len, cycle_scale=cycle_scale)
    records = []
    for specimen in dataset.specimens:
        counts = np.bincount(specimen.labels.ravel(), minlength=4)
        records.append({"name": specimen.name, "frames": len(specimen.cycles),
                        "windows": len(specimen.cycles) - 1,
                        "cycles": specimen.cycles.tolist(),
                        "shape": list(specimen.labels.shape[1:]),
                        "source_path": str(specimen.source_path), "sha256": specimen.sha256,
                        "class_counts": counts.tolist()})
    counts = np.sum([r["class_counts"] for r in records], axis=0, dtype=np.int64)
    return {"specimen_count": len(records), "frames": sum(r["frames"] for r in records),
            "windows": len(dataset), "planned_endpoint": int(cycle_scale),
            "max_seq_len": int(max_seq_len), "label_type": "paper_four_level_attenuation_severity",
            "class_counts": counts.tolist() if records else [0, 0, 0, 0],
            "specimens": records, "folds": leave_one_specimen_out(dataset.specimens),
            "limitations": [
                "Raw-colour-to-label preprocessing and the 500/550-width provenance were not supplied; no raw-image conversion is performed.",
                "Four ordinal attenuation grades do not directly measure physical delamination depth.",
                "100000 cycles is a planned observation endpoint, not an established failure event.",
                "Original NPY cycle assignments are retained; Exp 1 cycles 0/50 are not swapped to match appendix captions.",
                "Five independent specimens provide correlated inspection windows, not independent frame-level replicates.",
            ]}
