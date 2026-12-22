# Model Card — Baseline Helmet Detector

## Summary
The baseline weight artifact committed in `runs/detect/train/weights/best.pt` is a compact single-class object detector trained to localize `motorcycle-helmets`.

All metrics below are generated directly from `runs/detect/train/results.csv`, `args.yaml`, and `confusion_matrix.png` via `python -m ml.analyze_baseline` and surfaced interactively in the **Model Lab** tab of the HelmetGuard console.

## Artifact Profile
- **Weights file**: `best.pt` (`5.96 MB`)
- **Task**: Object detection
- **Classes**: `motorcycle-helmets` (single class)
- **Input resolution**: `640 × 640`
- **Training schedule**: `50` epochs, batch size `8`, total wall time `338.12s`
- **Close-mosaic epoch**: `40`
- **Original dataset hint**: `Dataset2` (local desktop path captured in `runs/detect/train/args.yaml`)

## Verified Training Metrics
| Metric | Value | Epoch |
| --- | --- | --- |
| Best `mAP@50` | `0.9529` | `13` |
| Best `mAP@50-95` | `0.7890` | `36` |
| Best `F1` | `0.9301` | `43` |
| Lowest `val/cls_loss` | `0.5695` | `31` |
| Final `mAP@50` | `0.9040` | `50` |
| Final `mAP@50-95` | `0.7645` | `50` |
| Final `F1` | `0.8828` | `50` |
| Final `Precision` / `Recall` | `0.8427` / `0.9268` | `50` |
| Final `train/cls_loss` vs. `val/cls_loss` | `0.2958` vs. `0.7865` (`2.66×` ratio) | `50` |

## Confusion Matrix Audit
Evaluated on `41` validation ground-truth instances (`runs/detect/train/confusion_matrix.png`):
- **True Positives**: `40`
- **False Positives (background)**: `9`
- **False Negatives**: `1`
- **Precision**: `81.63%`
- **Recall**: `97.56%`
- **F1**: `88.89%`

## Staged Visual Artifacts
The following authentic run outputs are staged in `public/artifacts/` and browsable inside the **Monitor → Baseline Audit** view and the **Model Lab** gallery:
- `val_batch0_pred.jpg` — Validation prediction mosaic revealing standalone product-photo imagery
- `confusion_matrix.png` & `confusion_matrix_normalized.png` — Raw and normalized validation confusion matrices
- `BoxPR_curve.png` — Precision-recall curve
- `BoxF1_curve.png` — F1 score vs. confidence threshold curve
- `labels.jpg` — Bounding-box size and spatial anchor distribution
- `results.png` — Combined loss and accuracy progression plot

## Known Limitations & Domain Gap
1. **Product-photo bias**: Visual inspection of `val_batch0_pred.jpg` shows standalone stock helmet images on plain backgrounds rather than riders in traffic, partial occlusion, dusk lighting, or camera motion blur.
2. **No negative / rider supervision**: Because only `motorcycle-helmets` is labeled, the baseline model cannot independently verify an unhelmeted rider. HelmetGuard handles this honestly via `helmet_only` mode and provides `dual_stage` (`person` + `helmet`) and `multi_class` (`helmet` / `no_helmet` / `person`) pipelines.
3. **Overfitting signal**: Validation classification loss bottoms out at epoch `31` (`0.5695`) and rises to `0.7865` by epoch `50` while training loss continues falling to `0.2958` (`2.66×` divergence).
4. **Small evaluation set**: With `41` ground-truth instances, a single detection shifts recall by `2.44%`. Expanding the validation set with stratified real-world rider footage is the highest-leverage next step.
5. **Legacy client bugs (resolved in HelmetGuard)**: The original app checked `label === "helmet"` instead of normalizing `motorcycle-helmets`, and divided default threshold `0.75` by `100` (`0.0075`). Both are fixed and covered by unit tests.

## Recommended Next Training Run
Use the multi-class recipe in `ml/configs/helmet_multi.yaml`:
1. Audit, validate annotations, deduplicate by SHA-256, and create stratified splits with `python -m ml.prepare_data`.
2. Train across `helmet`, `no_helmet`, and `person` with early stopping and cosine LR via `python -m ml.train`.
3. Evaluate per-class AP, calibration (Expected Calibration Error), optimal F1 threshold, and object-size error buckets with `python -m ml.evaluate`.
4. Export to ONNX with dynamic INT8 quantization and parity verification via `python -m ml.export --int8`.
5. Measure CPU/GPU latency percentiles and FPS via `python -m ml.benchmark`.
