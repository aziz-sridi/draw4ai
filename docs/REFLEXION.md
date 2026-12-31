# Reflection on the runs

## Problem and data

Guess what a person is drawing, from 10 classes of Google's Quick, Draw! dataset:
airplane, apple, bicycle, cat, clock, fish, house, star, tree, umbrella.

- 15,000 drawings per class (150,000 total), 28×28 grayscale, downloaded by
  `data/download_data.py`. Drawings are centered with their longest side scaled to
  fit the frame, which is also what the web page does with the user's strokes.
- Classes are perfectly balanced, so accuracy is not misleading. We still report
  macro-F1, which would show a class being sacrificed.
- Split: stratified 80/20 train/test (120,000 / 30,000), seed 42.
- `tests/samples.npz`: 20 extra drawings per class from rows after 15,000, never seen
  in training or testing. The API tests check the served model on them (≥ 90%).

## Metrics and why

| Metric | Why |
|---|---|
| `test_macro_f1` | **Selection metric.** It weighs every class equally, so the model is good at all 10 drawings, not just the easy ones. |
| `test_accuracy` | Simple to explain: share of drawings guessed right on the first try. |
| `test_top3_accuracy` | The game shows 3 guesses, so this is what the user experiences. |
| `test_log_loss` | Checks that the probabilities shown on the bars are well calibrated, not only the ranking. |
| `cpu_latency_ms` | Median single-image time with ONNX Runtime on 1 CPU thread, which is how we serve on the VPS. |

## Runs compared

| Run | Model | Epochs | Accuracy | Macro-F1 | Top-3 | Log loss | CPU latency |
|---|---|---|---|---|---|---|---|
| `mlp` | 2 hidden layers (256, 128) on flattened pixels | 15 | 92.43% | 0.9244 | 97.75% | 0.259 | 0.04 ms |
| `cnn` | 2 conv blocks (32, 64 filters) + dense head | 15 | 97.37% | 0.9737 | 99.10% | 0.099 | 0.26 ms |
| `cnn-aug` | same CNN + random rotation/scale/shift | 20 | **97.46%** | **0.9746** | 99.09% | **0.092** | 0.27 ms |

All runs trained on an RTX 5070 Ti (under 80 s each).

Baseline for reference: `training/train_autolog.py`, a logistic regression with MLflow
autologging (own experiment `quickdraw-autolog`), reaches 0.774 macro F1 on 500 drawings
per class. The notebook `notebooks/quickdraw_model.ipynb` gets 0.784 (logistic regression)
and 0.860 (small MLP) on 2,000 per class.

> The champion was trained with the script as of commit `52c1296` (CNN with 2 conv
> blocks). The current `train_mlflow.py` was then widened for the 345-class dataset
> (3 conv blocks of 64/128/256 filters, bf16, data streamed to the GPU). Its default data
> is still the 10 served classes (`data/quickdraw10`). A 1-epoch check gives 96.1%
> accuracy. A full retrain with it has not been run yet.

## Choice: `cnn-aug` (registered as `quickdraw-classifier@champion`)

- The CNN removes about two thirds of the MLP's errors (7.6% → 2.6%). Convolutions see
  local stroke shapes such as corners, circles and crossings wherever they appear, while
  the MLP must learn each pixel position separately.
- Augmentation gives a small gain on the test set but a better log loss. More
  importantly, people drawing on the web page don't center or scale their strokes like
  the dataset does. Small rotations and shifts make the model more robust to that,
  which the test set doesn't measure.
- The MLP is 6× faster, but 0.27 ms per image is already negligible next to network
  latency. On a 4-vCPU VPS this is thousands of predictions per second, so speed
  doesn't justify losing 5 accuracy points.

## Remaining errors

See `confusion_matrix.png` in each MLflow run. Champion, out of 3,000 test drawings per class:

| True → predicted | Count | Likely reason |
|---|---|---|
| airplane → star | 60 | Wings and tail drawn as pointed spikes |
| fish → airplane | 53 | Elongated body with fins looks like a fuselage with wings |
| umbrella → tree | 48 | Dome on a vertical stick looks like a canopy on a trunk |
| airplane → cat | 29 | Rough, unrecognizable scribbles |

Hardest classes: airplane (95.2% recall) and fish (95.7%). Easiest: bicycle (99.1%).
Some of these drawings are also ambiguous to a human: Quick, Draw! includes drawings
that the original game itself failed to recognize.
