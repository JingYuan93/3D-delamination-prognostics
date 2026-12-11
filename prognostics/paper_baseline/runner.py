"""Standalone paper baseline: causal rollout, fixed-epoch LOSO, auditable output.

Relative CLI paths are resolved from the extracted project root, not the shell's
working directory. No CLIP model, external workspace, or pretrained weights are
required. Smoke runs validate execution and are not scientific training results.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import csv
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from .paper_data import PaperDataset, audit_specimens, leave_one_specimen_out, load_specimens, make_sequence
from .paper_losses import paper_loss
from .paper_metrics import paper_metrics, summarize
from .paper_model import PaperForecaster, PaperModelConfig

ROOT = Path(__file__).resolve().parents[2]
VERSION = "paper_corrected_550x150_v1"
PALETTE = np.asarray([[255, 182, 193], [255, 255, 0], [0, 255, 255], [128, 128, 128]], dtype=np.uint8)


def resolve_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def new_output(value):
    directory = resolve_path(value)
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def read_config(path=None):
    path = resolve_path(path or "config.json")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg.get("version") != VERSION:
        raise ValueError("Unsupported configuration version")
    if (cfg.get("height"), cfg.get("width")) != (150, 550):
        raise ValueError("This corrected baseline requires original 550x150 labels")
    if cfg.get("cycle_scale") != 100000:
        raise ValueError("The user-agreed planned endpoint is 100000 cycles")
    if cfg.get("max_seq_len") != cfg["model"]["max_seq_len"]:
        raise ValueError("Dataset and model history lengths must match")
    PaperModelConfig(**cfg["model"])
    if cfg["epochs"] < 1 or cfg["learning_rate"] <= 0:
        raise ValueError("Positive epochs and learning rate are required")
    cfg["data_root"] = str(resolve_path(cfg["data_root"]))
    cfg["config_source"] = str(path)
    cfg["config_sha256"] = sha256(path)
    return cfg


def load_data(cfg):
    return load_specimens(cfg["data_root"], expected_shape=(cfg["height"], cfg["width"]))


def choose_device(value):
    value = "cuda" if value == "auto" and torch.cuda.is_available() else "cpu" if value == "auto" else value
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this Python environment; use --device cpu")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Supported devices: auto, cpu, cuda, cuda:N")
    if device.type == "cpu":
        torch.set_num_threads(2)
    return str(device)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def source_snapshot(out, cfg):
    """Capture only this independently distributable project's runtime files."""
    paths = sorted((ROOT / "prognostics/paper_baseline").glob("*.py"))
    paths += [ROOT / "prognostics/U-Tprognostic.py", ROOT / "requirements.txt", ROOT / "config.json"]
    result = {}
    for path in paths:
        rel = path.relative_to(ROOT)
        raw = path.read_bytes()
        dest = out / "source_snapshot" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        result[rel.as_posix()] = hashlib.sha256(raw).hexdigest()
    # A supplied alternate configuration may be outside the package.
    (out / "source_snapshot/effective_config_source.json").write_bytes(Path(cfg["config_source"]).read_bytes())
    return result


def score_row(prediction, truth, specimen, origin, target, step, seed, fold, method="paper"):
    return dict(method=method, seed=int(seed), fold=int(fold), specimen=specimen,
                origin_cycle=int(origin), target_cycle=int(target), horizon_step=int(step),
                horizon=int(target-origin), valid=True, **paper_metrics(prediction, truth))


def rollout(model, history_labels, history_cycles, future_cycles, cfg, device="cpu"):
    """Forecast using observed history plus previous predictions, never future truth."""
    labels = [np.asarray(frame).copy() for frame in history_labels]
    cycles, future = list(history_cycles), list(future_cycles)
    if not labels or len(labels) != len(cycles) or not future:
        raise ValueError("Nonempty matching history and future cycles are required")
    if any(isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)) or c < 0 for c in cycles + future):
        raise ValueError("Cycles must be nonnegative integers")
    combined = cycles + future
    if any(b <= a for a, b in zip(combined, combined[1:])) or future[-1] > cfg["cycle_scale"]:
        raise ValueError("Cycles must increase strictly and remain within the planned endpoint")
    model.eval()
    predictions = []
    with torch.no_grad():
        for target in future:
            seq, valid = make_sequence(np.stack(labels), cycles, target, cfg["max_seq_len"], cfg["cycle_scale"])
            with torch.cuda.amp.autocast(enabled=device.startswith("cuda")):
                logits = model(torch.from_numpy(seq[None]).to(device), torch.from_numpy(valid[None]).to(device))
            pred = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
            predictions.append(pred)
            labels = (labels + [pred])[-cfg["max_seq_len"]:]
            cycles = (cycles + [int(target)])[-cfg["max_seq_len"]:]
    return np.stack(predictions)


def evaluate_specimen(model, specimen, cfg, device, seed, fold, origin_limit=None):
    rows, predictions, origin_cycles, target_cycles = [], [], [], []
    count = len(specimen.cycles) - 1
    if origin_limit is not None:
        if origin_limit < 1:
            raise ValueError("Evaluation origin limit must be positive")
        count = min(count, origin_limit)
    for origin in range(count):
        targets = specimen.cycles[origin+1:]
        forecast = rollout(model, specimen.labels[:origin+1], specimen.cycles[:origin+1], targets, cfg, device)
        for step, (pred, target) in enumerate(zip(forecast, targets), start=1):
            truth = specimen.labels[origin+step]
            rows.append(score_row(pred, truth, specimen.name, specimen.cycles[origin], target, step, seed, fold))
            predictions.append(pred)
            origin_cycles.append(int(specimen.cycles[origin]))
            target_cycles.append(int(target))
    return rows, dict(labels=np.stack(predictions), origin_cycles=np.asarray(origin_cycles), target_cycles=np.asarray(target_cycles))


def summarize_runs(rows):
    result = summarize(rows)
    groups = defaultdict(list)
    for entry in result["by_fold_seed"]:
        groups[(entry["method"], entry["fold"], entry["specimen"])].append(entry)
    statistics = []
    for (method, fold, specimen), members in sorted(groups.items()):
        scores = {}
        for name in members[0]["metrics"]:
            values = np.asarray([member["metrics"][name] for member in members], dtype=float)
            scores[name] = dict(mean=float(values.mean()), sample_sd=float(values.std(ddof=1)) if len(values) > 1 else None)
        statistics.append(dict(method=method, fold=fold, specimen=specimen, n_seeds=len(members),
                               seeds=[m["seed"] for m in members], metrics=scores))
    result["seed_statistics"] = statistics
    result["seed_sd_convention"] = "Sample SD (ddof=1) across seed means within each fold; null if only one seed. Not specimen uncertainty."
    return result


def load_checkpoint(path, device="cpu"):
    path = resolve_path(path)
    kwargs = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    checkpoint = torch.load(path, map_location="cpu", **kwargs)
    if checkpoint.get("version") != VERSION:
        raise ValueError("Checkpoint is not from this corrected standalone baseline")
    model = PaperForecaster(PaperModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint


def audit(cfg, output):
    out = resolve_path(output)
    if out.exists():
        raise FileExistsError("Refusing to overwrite: {}".format(out))
    result = audit_specimens(load_data(cfg), cfg["max_seq_len"], cfg["cycle_scale"])
    result.update(version=VERSION, status="passed", config=cfg,
                  label_interpretation="Four ordinal relative attenuation grades; not measured physical delamination depth")
    save_json(out, result)
    return dict(output=str(out), specimens=result["specimen_count"], frames=result["frames"], windows=result["windows"])


def smoke(cfg, args):
    device = choose_device(args.device)
    specimens = load_data(cfg)
    if not 1 <= args.history_frames < len(specimens[0].cycles):
        raise ValueError("Smoke history must have 1..11 observed frames")
    out = new_output(args.output)
    report = dict(version=VERSION, status="running", scope="functional_check_only_not_trained_model", device=device,
                  full_resolution=[150, 550], physical_batch_size=1, history_frames=args.history_frames,
                  config=cfg, source_sha256=source_snapshot(out, cfg))
    save_json(out / "verification.json", report)
    start = time.time()
    try:
        seed_all(cfg["seed"])
        item = PaperDataset([specimens[0]], cfg["max_seq_len"], cfg["cycle_scale"])[args.history_frames-1]
        model = PaperForecaster(PaperModelConfig(**cfg["model"])).to(device).train()
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
        scaler = torch.cuda.amp.GradScaler(enabled=device.startswith("cuda"), init_scale=1024.0)
        batch = {k: torch.from_numpy(v[None]).to(device) for k, v in item.items() if isinstance(v, np.ndarray)}
        before = model.decoder.output.weight.detach().clone()
        with torch.cuda.amp.autocast(enabled=device.startswith("cuda")):
            logits = model(batch["seq"], batch["valid_mask"])
            losses = paper_loss(logits, batch["target"], batch["last_labels"], cfg["loss_weights"])
        if tuple(logits.shape) != (1, 4, 150, 550) or not all(bool(torch.isfinite(v)) for v in losses.values()):
            raise FloatingPointError("Invalid full-resolution output or nonfinite smoke loss")
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)
        if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
            raise FloatingPointError("Nonfinite smoke gradients")
        scaler.step(optimizer)
        scaler.update()
        if torch.equal(before, model.decoder.output.weight.detach()):
            raise RuntimeError("Smoke optimizer did not change model weights")
        optimizer.zero_grad(set_to_none=True)
        del logits
        # One recursive step confirms that the trained module uses the same input contract.
        prediction = rollout(model, specimens[0].labels[:args.history_frames], specimens[0].cycles[:args.history_frames],
                             [int(specimens[0].cycles[args.history_frames])], cfg, device)
        assert prediction.shape == (1, 150, 550)
        report.update(status="passed", optimizer_steps=1, weights_changed=True, finite_gradients=True,
                      loss_components={k: float(v.detach()) for k, v in losses.items()},
                      prediction_shape=list(prediction.shape), elapsed_seconds=time.time()-start,
                      trained_checkpoint_saved=False, torch_version=str(torch.__version__))
    except BaseException as exc:
        report.update(status="failed", error=repr(exc), elapsed_seconds=time.time()-start)
        save_json(out / "verification.json", report)
        raise
    save_json(out / "verification.json", report)
    return report


def parse_seeds(values):
    result = []
    for value in values:
        if ":" in value:
            start, stop = map(int, value.split(":"))
            result.extend(range(start, stop))
        else:
            result.append(int(value))
    if not result or len(set(result)) != len(result) or any(not 0 <= seed < 2**32 for seed in result):
        raise ValueError("Seeds must be unique integers in [0, 2**32); ranges such as 0:20 exclude the endpoint")
    return result


def train(cfg, args):
    cfg = copy.deepcopy(cfg)
    cfg["epochs"] = args.epochs if args.epochs is not None else cfg["epochs"]
    micro = args.micro_batch_size if args.micro_batch_size is not None else cfg["batch_size"]
    effective = cfg["batch_size"]
    if cfg["epochs"] < 1 or micro < 1 or effective < micro or effective % micro:
        raise ValueError("Positive epochs and an effective batch divisible by physical micro batch are required")
    if args.max_train_batches is not None and args.max_train_batches < 1:
        raise ValueError("--max-train-batches must be positive")
    if args.eval_origins is not None and args.eval_origins < 1:
        raise ValueError("--eval-origins must be positive")
    seeds = parse_seeds(args.seeds or [str(cfg["seed"])])
    specimens = load_data(cfg)
    folds = leave_one_specimen_out(specimens)
    selected = args.folds or list(range(1, len(folds)+1))
    if len(set(selected)) != len(selected) or any(f < 1 or f > len(folds) for f in selected):
        raise ValueError("Unique one-based folds 1..5 are required; fold 5 holds out Exp 7")
    device = choose_device(args.device)
    out = new_output(args.output)
    limited = args.max_train_batches is not None or args.eval_origins is not None or cfg["epochs"] != 50
    provenance = dict(version=VERSION, status="running", scope="functional_check" if limited else "fixed_epoch_loso",
                      config=cfg, device=device, folds=selected, seeds=seeds, physical_batch_size=micro,
                      effective_batch_size=effective, epochs=cfg["epochs"], data_sha256={s.name:s.sha256 for s in specimens},
                      source_sha256=source_snapshot(out, cfg), checkpoint_selection="fixed_final_epoch_without_test_selection",
                      batchnorm_note="Micro-batch accumulation does not reproduce physical batch-4 BatchNorm statistics" if micro != effective else "Physical batch size 4; final batch may be smaller",
                      torch_version=str(torch.__version__), automatic_evaluation=not args.skip_evaluation,
                      max_train_batches=args.max_train_batches, eval_origins=args.eval_origins)
    save_json(out / "provenance.json", provenance)
    rows, logs = [], []
    start = time.time()
    try:
        for seed in seeds:
            for fold_no in selected:
                seed_all(seed)
                fold = folds[fold_no-1]
                training = [s for s in specimens if s.name in fold["train_names"]]
                heldout = next(s for s in specimens if s.name == fold["test_name"])
                dataset = PaperDataset(training, cfg["max_seq_len"], cfg["cycle_scale"])
                loader = DataLoader(dataset, batch_size=micro, shuffle=True, num_workers=0,
                                    generator=torch.Generator().manual_seed(seed), pin_memory=device.startswith("cuda"))
                model_config = PaperModelConfig(**cfg["model"])
                model = PaperForecaster(model_config).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
                scaler = torch.cuda.amp.GradScaler(enabled=device.startswith("cuda"))
                accumulation = effective // micro
                num_batches = min(len(loader), args.max_train_batches or len(loader))
                fold_optimizer_steps = 0
                for epoch in range(1, cfg["epochs"]+1):
                    model.train()
                    total, seen, steps, skipped = {}, 0, 0, 0
                    optimizer.zero_grad(set_to_none=True)
                    for batch_idx, batch in enumerate(loader):
                        if batch_idx >= num_batches:
                            break
                        batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
                        group_start = (batch_idx // accumulation) * accumulation
                        group_end = min(group_start + accumulation, num_batches)
                        group_examples = min(group_end * micro, len(dataset)) - group_start * micro
                        n = len(batch["target"])
                        with torch.cuda.amp.autocast(enabled=device.startswith("cuda")):
                            logits = model(batch["seq"], batch["valid_mask"])
                            losses = paper_loss(logits, batch["target"], batch["last_labels"], cfg["loss_weights"])
                            loss = losses["total"] * (n / group_examples)
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError("Nonfinite training loss")
                        scaler.scale(loss).backward()
                        if batch_idx + 1 == group_end:
                            old_scale = scaler.get_scale()
                            if not scaler.is_enabled() and not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
                                raise FloatingPointError("Nonfinite gradients")
                            scaler.step(optimizer)
                            scaler.update()
                            was_skipped = scaler.get_scale() < old_scale
                            skipped += int(was_skipped)
                            steps += int(not was_skipped)
                            optimizer.zero_grad(set_to_none=True)
                        for name, value in losses.items():
                            total[name] = total.get(name, 0.0) + float(value.detach()) * n
                        seen += n
                    event = dict(seed=seed, fold=fold_no, heldout=heldout.name, epoch=epoch, training_examples=seen,
                                 optimizer_steps=steps, amp_skipped_steps=skipped, **{k:v/seen for k,v in total.items()})
                    fold_optimizer_steps += steps
                    logs.append(event)
                    save_json(out / "training_history.json", logs)
                    print(json.dumps(event), flush=True)
                if fold_optimizer_steps == 0:
                    raise RuntimeError("Every optimizer update was skipped; refusing to save an untrained checkpoint")
                checkpoint = dict(version=VERSION, state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                                  model_config=asdict(model_config), config=cfg, fold=fold, fold_number=fold_no,
                                  seed=seed, epochs=cfg["epochs"], scope=provenance["scope"],
                                  data_sha256=provenance["data_sha256"], source_sha256=provenance["source_sha256"],
                                  physical_batch_size=micro, effective_batch_size=effective,
                                  successful_optimizer_steps=fold_optimizer_steps)
                checkpoint_path = out / ("fold%d_seed%d.pt" % (fold_no, seed))
                torch.save(checkpoint, checkpoint_path)
                if not args.skip_evaluation:
                    part, arrays = evaluate_specimen(model, heldout, cfg, device, seed, fold_no, args.eval_origins)
                    rows.extend(part)
                    np.savez_compressed(out / ("fold%d_seed%d_predictions.npz" % (fold_no, seed)), **arrays)
                    save_csv(out / "test_pairs.csv", rows)
                    save_json(out / "results.json", dict(version=VERSION, scope=provenance["scope"], **summarize_runs(rows)))
                print("saved {}".format(checkpoint_path.name), flush=True)
                del model, optimizer, scaler, checkpoint
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
        provenance.update(status="complete", elapsed_seconds=time.time()-start)
    except BaseException as exc:
        provenance.update(status="failed", error=repr(exc), elapsed_seconds=time.time()-start)
        save_json(out / "provenance.json", provenance)
        raise
    save_json(out / "provenance.json", provenance)
    return dict(output=str(out), scope=provenance["scope"], folds=selected, seeds=seeds, status="complete")


def checked_specimen(checkpoint, specimens, name=None):
    name = checkpoint["fold"]["test_name"] if name is None else name
    if name != checkpoint["fold"]["test_name"]:
        raise ValueError("Use the checkpoint whose held-out specimen matches --specimen")
    found = [s for s in specimens if s.name == name]
    if len(found) != 1:
        raise ValueError("Unknown specimen: {}".format(name))
    specimen = found[0]
    if specimen.sha256 != checkpoint["data_sha256"].get(name):
        raise ValueError("Dataset differs from the checkpoint's recorded label file")
    return specimen


def evaluate(cfg, args):
    if resolve_path(args.output).exists():
        raise FileExistsError("Refusing to overwrite: {}".format(resolve_path(args.output)))
    device = choose_device(args.device)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    specimen = checked_specimen(ckpt, load_data(cfg))
    out = new_output(args.output)
    rows, arrays = evaluate_specimen(model, specimen, ckpt["config"], device, ckpt["seed"], ckpt["fold_number"], args.eval_origins)
    np.savez_compressed(out / "predictions.npz", **arrays)
    save_csv(out / "test_pairs.csv", rows)
    result = dict(version=VERSION, scope=ckpt["scope"], checkpoint_sha256=sha256(resolve_path(args.checkpoint)),
                  status="complete", partial_evaluation=args.eval_origins is not None, **summarize_runs(rows))
    save_json(out / "results.json", result)
    return dict(output=str(out), valid_forecasts=len(rows), scope=ckpt["scope"])


def predict(cfg, args):
    if resolve_path(args.output).exists():
        raise FileExistsError("Refusing to overwrite: {}".format(resolve_path(args.output)))
    device = choose_device(args.device)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    specimen = checked_specimen(ckpt, load_data(cfg), args.specimen)
    matches = np.flatnonzero(specimen.cycles == args.origin)
    if len(matches) != 1:
        raise ValueError("--origin must be an actually observed cycle")
    origin = int(matches[0])
    # Future labels are not passed to rollout, and no prediction-time score is used.
    prediction = rollout(model, specimen.labels[:origin+1], specimen.cycles[:origin+1], args.targets, ckpt["config"], device)
    out = new_output(args.output)
    np.savez_compressed(out / "predictions.npz", labels=prediction, target_cycles=np.asarray(args.targets),
                        history_cycles=specimen.cycles[:origin+1], origin_cycle=args.origin)
    for labels, cycle in zip(prediction, args.targets):
        Image.fromarray(PALETTE[labels]).save(out / ("severity_%d.png" % cycle))
    metadata = dict(version=VERSION, specimen=specimen.name, origin_cycle=args.origin, target_cycles=args.targets,
                    history_cycles=specimen.cycles[:origin+1].tolist(), checkpoint_scope=ckpt["scope"],
                    checkpoint_sha256=sha256(resolve_path(args.checkpoint)), data_sha256=specimen.sha256,
                    prediction_policy="recursive_free_argmax_no_hard_constraint", future_truth_used_as_input=False,
                    planned_endpoint=ckpt["config"]["cycle_scale"], output_shape=list(prediction.shape))
    save_json(out / "metadata.json", metadata)
    return dict(output=str(out), prediction_shape=list(prediction.shape), checkpoint_scope=ckpt["scope"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json", help="Configuration, relative to package root unless absolute")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("audit", help="Validate original 550x150 labels and causal training windows")
    p.add_argument("--output", default="outputs/audit.json")
    p = sub.add_parser("smoke", help="One full-resolution forward/backward/optimizer step; no trained checkpoint")
    p.add_argument("--device", default="auto")
    p.add_argument("--history-frames", type=int, default=2)
    p.add_argument("--output", default="outputs/smoke")
    p = sub.add_parser("train", help="Fixed-epoch leave-one-specimen-out training and recursive evaluation")
    p.add_argument("--device", default="auto")
    p.add_argument("--folds", type=int, nargs="+", help="1..5; fold 5 holds out Exp 7; default all")
    p.add_argument("--seeds", nargs="+", help="Seed integers or half-open range, e.g. 0:20 for 20 seeds")
    p.add_argument("--epochs", type=int, help="Override 50; marked functional_check")
    p.add_argument("--micro-batch-size", type=int, help="Physical batch for accumulation; BatchNorm differs if below 4")
    p.add_argument("--max-train-batches", type=int, help="Diagnostic limit; marked functional_check")
    p.add_argument("--eval-origins", type=int, help="Diagnostic limit; marked functional_check")
    p.add_argument("--skip-evaluation", action="store_true", help="Save weights only; evaluate later")
    p.add_argument("--output", default="outputs/training")
    p = sub.add_parser("evaluate", help="Evaluate all valid origin-target pairs for the checkpoint's held-out specimen")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--eval-origins", type=int)
    p.add_argument("--output", default="outputs/evaluation")
    p = sub.add_parser("predict", help="Predict specified future cycles from a known history cutoff")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--specimen", required=True, choices=["Exp 1", "Exp 2", "Exp 3", "Exp 4", "Exp 7"])
    p.add_argument("--origin", required=True, type=int)
    p.add_argument("--targets", required=True, type=int, nargs="+")
    p.add_argument("--output", default="outputs/prediction")
    args = parser.parse_args(argv)
    cfg = read_config(args.config)
    if args.command == "audit":
        result = audit(cfg, args.output)
    else:
        result = globals()[args.command](cfg, args)
    print(json.dumps(result, ensure_ascii=True), flush=True)
    return result
