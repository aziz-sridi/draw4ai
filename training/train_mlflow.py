"""Train a Quick, Draw! classifier and track the run with MLflow.

Examples (from the repository root):
    python training/train_mlflow.py --arch mlp
    python training/train_mlflow.py --arch cnn
    python training/train_mlflow.py --arch cnn --augment

Each run logs its parameters, per-epoch curves, test metrics, a confusion
matrix and the model itself as ONNX (the format served by the API, on CPU).
"""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from mlflow.models import infer_signature
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "quickdraw.npz"
EXPERIMENT = "quickdraw-classifier"


def setup_mlflow() -> None:
    """Tracking server from MLFLOW_TRACKING_URI, else a local SQLite store."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        artifacts = None if uri.startswith("http") else (ROOT / "mlruns").as_uri()
        mlflow.create_experiment(EXPERIMENT, artifact_location=artifacts)
    mlflow.set_experiment(EXPERIMENT)


class MLP(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):  # x: (N, 784) in [0, 1]
        return self.net(x)


class CNN(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 32), block(32, 64))  # 28 -> 14 -> 7
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(128, n_classes),
        )

    def forward(self, x):  # x: (N, 784) in [0, 1]
        return self.head(self.features(x.view(-1, 1, 28, 28)))


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random small rotation, scale and shift, applied on the GPU per batch."""
    n = x.shape[0]
    img = x.view(n, 1, 28, 28)
    angle = (torch.rand(n, device=x.device) - 0.5) * 2 * np.deg2rad(12)
    scale = 1 + (torch.rand(n, device=x.device) - 0.5) * 0.2
    shift = (torch.rand(n, 2, device=x.device) - 0.5) * 0.15
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([torch.stack([cos, -sin, shift[:, 0]], 1),
                         torch.stack([sin, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, img.shape, align_corners=False)
    return F.grid_sample(img, grid, align_corners=False).view(n, 784)


@torch.no_grad()
def predict_proba(model, x_u8: torch.Tensor, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    out = [F.softmax(model(x_u8[i:i + batch_size].float() / 255), 1)
           for i in range(0, len(x_u8), batch_size)]
    return torch.cat(out).cpu().numpy()


def export_onnx(model: nn.Module, classes: list[str], path: Path) -> onnx.ModelProto:
    """Export model + softmax to ONNX; class names are stored in the metadata."""
    wrapped = nn.Sequential(model, nn.Softmax(dim=1)).cpu().eval()
    torch.onnx.export(
        wrapped, (torch.zeros(1, 784),), str(path),
        input_names=["pixels"], output_names=["probabilities"],
        dynamic_shapes=({0: torch.export.Dim("batch")},), dynamo=True,
    )
    proto = onnx.load(str(path))
    onnx.helper.set_model_props(proto, {"classes": json.dumps(classes)})
    onnx.save(proto, str(path))
    return proto


def cpu_latency_ms(path: Path, n: int = 200) -> float:
    """Median single-image latency on one CPU thread (the VPS serving setup)."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    x = np.random.rand(1, 784).astype(np.float32)
    times = []
    for _ in range(n):
        t = time.perf_counter()
        sess.run(None, {"pixels": x})
        times.append(time.perf_counter() - t)
    return float(np.median(times) * 1000)


def main() -> None:
    p = argparse.ArgumentParser(description="Train a Quick, Draw! classifier")
    p.add_argument("--arch", choices=["mlp", "cnn"], default="cnn")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-per-class", type=int, default=None,
                   help="use only N drawings per class (quick CI runs)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--run-name", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = np.load(args.data)
    X, y, classes = data["X"], data["y"], [str(c) for c in data["classes"]]
    if args.max_per_class:
        keep = np.concatenate([np.where(y == k)[0][:args.max_per_class]
                               for k in range(len(classes))])
        X, y = X[keep], y[keep]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=args.seed)

    X_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    X_te_t = torch.from_numpy(X_te).to(device)

    model = (MLP if args.arch == "mlp" else CNN)(len(classes)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    setup_mlflow()
    run_name = args.run_name or f"{args.arch}{'-aug' if args.augment else ''}"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "arch": args.arch, "augment": args.augment, "epochs": args.epochs,
            "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed,
            "n_train": len(y_tr), "n_test": len(y_te), "n_classes": len(classes),
            "n_params": sum(p.numel() for p in model.parameters()),
            "device": device,
        })
        mlflow.set_tag("classes", ",".join(classes))

        start = time.time()
        for epoch in range(args.epochs):
            model.train()
            perm = torch.randperm(len(y_tr_t), device=device)
            total, correct, loss_sum = 0, 0, 0.0
            for i in range(0, len(perm), args.batch_size):
                idx = perm[i:i + args.batch_size]
                xb = X_tr_t[idx].float() / 255
                if args.augment:
                    xb = augment(xb)
                logits = model(xb)
                loss = F.cross_entropy(logits, y_tr_t[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_sum += loss.item() * len(idx)
                correct += (logits.argmax(1) == y_tr_t[idx]).sum().item()
                total += len(idx)
            sched.step()
            test_acc = float((predict_proba(model, X_te_t).argmax(1) == y_te).mean())
            mlflow.log_metrics({"train_loss": loss_sum / total,
                                "train_accuracy": correct / total,
                                "test_accuracy_epoch": test_acc}, step=epoch)
            print(f"epoch {epoch + 1:2d}/{args.epochs}  loss {loss_sum / total:.4f}  "
                  f"train_acc {correct / total:.4f}  test_acc {test_acc:.4f}")

        proba = predict_proba(model, X_te_t)
        pred = proba.argmax(1)
        top3 = np.argsort(-proba, 1)[:, :3]
        metrics = {
            "test_accuracy": float((pred == y_te).mean()),
            "test_macro_f1": float(f1_score(y_te, pred, average="macro")),
            "test_top3_accuracy": float((top3 == y_te[:, None]).any(1).mean()),
            "test_log_loss": float(-np.log(proba[np.arange(len(y_te)), y_te] + 1e-12).mean()),
            "train_time_s": time.time() - start,
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fig, ax = plt.subplots(figsize=(8, 8))
            ConfusionMatrixDisplay(confusion_matrix(y_te, pred, normalize="true"),
                                   display_labels=classes).plot(
                ax=ax, xticks_rotation=45, values_format=".2f", colorbar=False)
            ax.set_title(f"{run_name} - test confusion matrix")
            fig.tight_layout()
            fig.savefig(tmp / "confusion_matrix.png", dpi=120)
            plt.close(fig)
            mlflow.log_artifact(str(tmp / "confusion_matrix.png"))

            onnx_path = tmp / "model.onnx"
            proto = export_onnx(model, classes, onnx_path)
            metrics["cpu_latency_ms"] = cpu_latency_ms(onnx_path)
            example = (X_te[:2].astype(np.float32) / 255)
            signature = infer_signature(example, proba[:2].astype(np.float32))
            # One self-contained .onnx file: the API serves exactly this file.
            mlflow.onnx.log_model(proto, name="model", signature=signature,
                                  save_as_external_data=False)

        mlflow.log_metrics(metrics)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
