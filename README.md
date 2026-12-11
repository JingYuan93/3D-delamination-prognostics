# Prior information-aided severity-graded fatigue delamination prognostics in composites

[中文说明](README.zh-CN.md)

This repository contains ultrasonic C-scan-derived severity labels and a corrected, standalone implementation of the paper's CNN–temporal Transformer forecasting method. The model predicts future **four-grade spatial maps**, representing both the delamination outline and its internal relative attenuation distribution. The grades are not calibrated measurements of delamination depth.

The implementation uses the supplied **550 × 150** labels, a **preset 100000-cycle endpoint**, and leave-one-specimen-out evaluation. It has no CLIP or web-application dependency. Earlier code remains available in Git history.

## Data and label conventions

The five independent specimens are `Exp 1`, `Exp 2`, `Exp 3`, `Exp 4`, and `Exp 7`, with 12, 10, 10, 10, and 11 observations respectively: **53 maps in total**. Fold 5 holds out `Exp 7`.

- `feature_map+reconstruction/` contains the original 550 × 150 labels and reconstructed images. The default loader reads only these label files and verifies array shape `[150, 550]`.
- Each NPY stores a dictionary mapping **cycle-number strings to two-dimensional integer label maps**. It does not store prebuilt five-channel tensors. Four one-hot channels and one cycle channel are constructed when loading a history.
- `APPENDIX/` contains the original C-scan image plates. The raw RGB-to-label preprocessing program is not included; the implementation uses the supplied labels directly.
- `prognostics/data/` and `data_110/`, `data_220/`, `data_330/`, `data_440/` are retained historical resolution variants and are not selected by the default configuration.
- For `Exp 1`, the original NPY key `"0"` is the initial 0-cycle observation; key `"50"` remains a separate 50-cycle observation. Their labels are not swapped, merged, or removed.

The fixed reconstruction palette follows the paper's amplitude discretization:

| Label | Original dB bins | Display color | Interpretation |
|---|---|---|---|
| 0 | 0, −2, −4, −6 | Pink | Background or minor attenuation |
| 1 | −8, −10, −12, −14 | Yellow | Lower attenuation severity |
| 2 | −16, −18, −20, −22 | Cyan | Intermediate attenuation severity |
| 3 | Below −22 | Gray | Higher attenuation severity |

These display colors are category identifiers, not a direct reinterpretation of every raw C-scan RGB value or a measurement of ply-level depth. The 53 observations are correlated measurements from **five specimens**, not 53 independent experimental replicates.

## Installation and quick checks

Use Python 3.8 or newer in a separate environment. Install a CPU or CUDA build of PyTorch appropriate for the machine, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
python prognostics/U-Tprognostic.py audit
python prognostics/U-Tprognostic.py smoke --device cpu --history-frames 2 --output outputs/my_smoke
python -m pytest tests -q
```

`audit` validates the five specimens, 53 maps, source hashes, **48 one-step training windows**, and the five folds. `smoke` uses the default network at full spatial resolution for one forward/backward/optimizer step and a prediction check. It does not save a trained checkpoint. Use `--device cuda` for the GPU check.

Relative configuration, data, and output paths are resolved from the repository root, even when the script is launched from another directory. Existing output files/directories are not overwritten; choose a new output path for a repeated run. Each subcommand supports `--help`. A custom configuration is supplied before the subcommand: `python prognostics/U-Tprognostic.py --config config.json audit`.

## Training, evaluation, and prediction

The defaults in `config.json` are 50 epochs, Adam with learning rate `1e-4`, physical batch size 4, history length 10, bottleneck dimension 256, a two-layer Transformer with 8 heads, and feed-forward dimension 1024. CUDA training uses mixed precision; CPU execution uses FP32. The checkpoint is taken at the fixed final epoch, without selecting epochs using the held-out specimen.

Train all five folds with one seed:

```bash
python prognostics/U-Tprognostic.py train --device cuda --seeds 42 --output outputs/baseline_seed42
```

Run all five folds with 20 independent initializations (`0:20` means seeds 0 through 19):

```bash
python prognostics/U-Tprognostic.py train --device cuda --folds 1 2 3 4 5 --seeds 0:20 --output outputs/baseline_20seeds
```

Train one fold, evaluate its held-out specimen, and forecast from a known history:

```bash
python prognostics/U-Tprognostic.py train --device cuda --folds 1 --seeds 42 --output outputs/fold1
python prognostics/U-Tprognostic.py evaluate --checkpoint outputs/fold1/fold1_seed42.pt --output outputs/fold1_evaluation
python prognostics/U-Tprognostic.py predict --checkpoint outputs/fold1/fold1_seed42.pt --specimen "Exp 1" --origin 7500 --targets 17500 50000 100000 --output outputs/exp1_prediction
```

The checkpoint must hold out the requested specimen. `predict` uses only observations at or before `--origin`, then appends its own predictions at the requested target cycles. It does not feed future measured maps into the forecast. Different target schedules can produce different recursive trajectories. Outputs include the original categorical arrays, prediction metadata, and PNG reconstructions.

The normalization constant and upper forecast bound are fixed at **100000 cycles**. This is a planned observation endpoint, not an inferred failure life. Target cycles must be strictly increasing, follow the known history, and remain within this bound.

Training with ten full-resolution frames and physical batch size 4 can require substantial GPU memory. An explicit lower-memory option is:

```bash
python prognostics/U-Tprognostic.py train --device cuda --micro-batch-size 1 --seeds 42 --output outputs/microbatch_seed42
```

Gradient accumulation retains an effective batch size of 4, but BatchNorm statistics are computed per micro-batch and therefore differ from physical batch-4 training. This choice is recorded in the run metadata. Spatial chunking of temporal attention and optional gradient checkpointing also reduce memory use.

## Corrected implementation details

| Component | Current behavior |
|---|---|
| History windows | All `N−1` one-step transitions per specimen; histories shorter than 10 are left-padded. Invalid frames are excluded from the CNN and masked in attention. |
| Target-cycle conditioning | The final valid frame's fifth channel receives the requested target-cycle ratio; earlier frames retain their observation-cycle ratios. |
| Weighted cross-entropy | Target background pixels have weight 1; target damage pixels have weight 1.5. |
| Dice and Jaccard | Computed from the summed probability of classes 1–3 and the binary target damage mask. |
| Severity prior | Differentiable penalty `mean(relu(last_labels - sum(c * P_c)))`. |
| Expansion prior | A horizontal 1 × 3, stride-1 dilation of the training target damage mask is compared with predicted damage probability. |
| Recursive inference | The model's categorical prediction is fed back directly; no pixelwise maximum or forced growth is applied. |
| Metrics | Full-image `CRA = 1 - mean(abs(pred - truth)) / 3`, damage-class macro F1, per-class scores/support, and binary overlap scores. |
| Aggregation | Only valid origin–target pairs are included; means are computed within specimen/seed before specimen balancing. Seed variation uses sample SD within each fold. |

The expected-class severity penalty is an explicit differentiable interpretation of the paper's soft prior. The target-time channel placement follows the original code's intended conditioning convention; the paper does not specify a unique fusion layer. The CNN follows the original two-pooling-stage design and Fig. 4, with Transformer residual connections and LayerNorm; no additional cross-scale skip concatenations are introduced. Decoder logits are resized back to the original dimensions.

Damage-F1 always averages classes 1, 2, and 3. If a class is absent from both prediction and truth, its F1 is recorded as zero, with support flags reported separately. A single seed has no estimable sample SD, so that field is `null`. The original labels, including occasional grade decreases, are retained.

## Validation status and repository layout

Functional validation of this corrected implementation passed **76 tests** under Python 3.11 / PyTorch 2.2. The default D=256 network also completed a full-resolution GPU forward/backward/optimizer step and CLI prediction check under Python 3.8 / PyTorch 1.11 on an RTX 3060 Laptop GPU, with two valid history frames.

These checks establish execution and data/metric behavior. They are not a completed 50-epoch, five-fold, 20-seed experiment, and do not establish reproduction of the paper's numerical results. No trained research checkpoint is included.

| Path | Purpose |
|---|---|
| `prognostics/U-Tprognostic.py` | Unified `audit`, `smoke`, `train`, `evaluate`, and `predict` entry point |
| `prognostics/paper_baseline/` | Standalone data, model, loss, metric, and experiment modules |
| `config.json` | Default experiment configuration |
| `feature_map+reconstruction/` | Original 550 × 150 labels and reconstructed images |
| `tests/` | Data, padding, gradient, metric, causal-rollout, and portability checks |
| `prognostics/run_tu.sh` / `run.cmd` | Shell and Windows command launchers |

## Citation and contact

If you use the data or method, please cite the relevant work:

- **Prior information-aided severity-graded fatigue delamination prognostics in composites.**
- **Particle filter-based delamination shape prediction in composites subjected to fatigue loading.**
- **Multiple local particle filter for high-dimensional system identification.**

For collaboration or questions, contact yuanjing930418@gmail.com.
