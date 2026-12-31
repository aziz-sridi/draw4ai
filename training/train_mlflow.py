"""Train a Quick, Draw! classifier and track the run with MLflow.

Examples (from the repository root), on the 10 classes the API serves (data/quickdraw10):
    python training/train_mlflow.py --arch mlp --epochs 15
    python training/train_mlflow.py --arch cnn --epochs 15
    python training/train_mlflow.py --arch cnn --augment --epochs 20
    python training/train_mlflow.py --data data/quickdraw --epochs 8      # all 345 classes
    python training/train_mlflow.py --data data/quickdraw_ci --epochs 1   # quick check

Each run logs its parameters, per-epoch curves, test metrics, per-class results,
the most frequent confusions and the model itself as ONNX (the format served by
the API, on CPU).

The full dataset (345 classes x 50,000 drawings, 13.5 GB of uint8) does not fit on
the GPU as floats, so it stays in RAM as uint8 and is streamed to the GPU in chunks
gathered by a background thread while the previous chunk trains.
"""
import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlflow
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from mlflow.models import infer_signature
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "quickdraw10"
EXPERIMENT = "quickdraw-classifier"
CHUNK_ROWS = 1 << 17  # rows moved to the GPU at once (~100 MB of uint8)


def setup_mlflow() -> None:
    """Tracking server from MLFLOW_TRACKING_URI, else a local SQLite store."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        artifacts = None if uri.startswith("http") else (ROOT / "mlruns").as_uri()
        mlflow.create_experiment(EXPERIMENT, artifact_location=artifacts)
    mlflow.set_experiment(EXPERIMENT)


def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """X uint8 (n, 784) loaded into RAM, y int64 (n,), class names (see data/download_data.py)."""
    X = np.load(path / "X.npy", mmap_mode="r")
    y = np.load(path / "y.npy")
    classes = json.loads((path / "classes.json").read_text())
    return np.ascontiguousarray(X), y, classes


class MLP(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, n_classes),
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

        self.features = nn.Sequential(block(1, 64), block(64, 128), block(128, 256))  # 28->14->7->3
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(256 * 3 * 3, 512), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(512, n_classes),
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


def chunks(X: np.ndarray, y: np.ndarray, idx: np.ndarray, device: str):
    """Yield (uint8 pixels, labels) on `device` for rows `idx`, in order, CHUNK_ROWS at a time.

    The next chunk is gathered from RAM by a background thread while the caller
    works on the current one.
    """
    def gather(i):
        rows = np.sort(idx[i:i + CHUNK_ROWS])  # sorted reads are faster; order inside a chunk
        return torch.from_numpy(X[rows]), torch.from_numpy(y[rows])  # is reshuffled on GPU

    with ThreadPoolExecutor(1) as pool:
        starts = range(0, len(idx), CHUNK_ROWS)
        pending = pool.submit(gather, 0) if len(idx) else None
        for i in starts:
            xb, yb = pending.result()
            if i + CHUNK_ROWS < len(idx):
                pending = pool.submit(gather, i + CHUNK_ROWS)
            yield xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)


def autocast(device: str):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda")


@torch.no_grad()
def evaluate(model, X, y, idx, device, batch_size: int = 8192) -> dict[str, np.ndarray]:
    """Top-1 prediction, top-3 and probability of the true class for rows `idx`, in sorted order."""
    model.eval()
    pred, top3, p_true, labels = [], [], [], []
    for xc, yc in chunks(X, y, idx, device):
        for i in range(0, len(yc), batch_size):
            with autocast(device):
                logits = model(xc[i:i + batch_size].float() / 255)
            proba = F.softmax(logits.float(), 1)
            yb = yc[i:i + batch_size]
            t3 = proba.topk(3, 1).indices
            pred.append(t3[:, 0].cpu())
            top3.append(t3.cpu())
            p_true.append(proba.gather(1, yb[:, None])[:, 0].cpu())
            labels.append(yb.cpu())
    return {k: torch.cat(v).numpy() for k, v in
            dict(pred=pred, top3=top3, p_true=p_true, y=labels).items()}


def export_onnx(model: nn.Module, classes: list[str], path: Path) -> onnx.ModelProto:
    """Export model + softmax to ONNX; class names are stored in the metadata."""
    model = model.cpu().float().to(memory_format=torch.contiguous_format)
    wrapped = nn.Sequential(model, nn.Softmax(dim=1)).eval()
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


def log_class_report(ev: dict, classes: list[str], tmp: Path) -> None:
    """per_class.csv (precision/recall/F1) and top_confusions.csv (most frequent errors)."""
    p, r, f, _ = precision_recall_fscore_support(ev["y"], ev["pred"],
                                                 labels=range(len(classes)), zero_division=0)
    lines = ["class,precision,recall,f1"] + [
        f"{c},{p[k]:.4f},{r[k]:.4f},{f[k]:.4f}" for k, c in enumerate(classes)]
    (tmp / "per_class.csv").write_text("\n".join(lines) + "\n")

    wrong = ev["y"] != ev["pred"]
    pairs, counts = np.unique(np.stack([ev["y"][wrong], ev["pred"][wrong]], 1),
                              axis=0, return_counts=True)
    top = np.argsort(-counts, kind="stable")[:50]
    lines = ["true,predicted,count"] + [
        f"{classes[a]},{classes[b]},{n}" for (a, b), n in zip(pairs[top], counts[top])]
    (tmp / "top_confusions.csv").write_text("\n".join(lines) + "\n")
    mlflow.log_artifact(str(tmp / "per_class.csv"))
    mlflow.log_artifact(str(tmp / "top_confusions.csv"))


def main(argv: list[str] | None = None) -> str:
    """Train, log one MLflow run and return its run id."""
    p = argparse.ArgumentParser(description="Train a Quick, Draw! classifier")
    p.add_argument("--arch", choices=["mlp", "cnn"], default="cnn")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--test-size", type=float, default=0.1)
    p.add_argument("--max-per-class", type=int, default=None,
                   help="use only the first N drawings of each class")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--run-name", default=None)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True

    X, y, classes = load_dataset(args.data)
    rows = np.arange(len(y))
    if args.max_per_class:
        rows = np.concatenate([np.where(y == k)[0][:args.max_per_class]
                               for k in range(len(classes))])
    tr_idx, te_idx = train_test_split(rows, test_size=args.test_size, stratify=y[rows],
                                      random_state=args.seed)
    te_idx = np.sort(te_idx)

    model = (MLP if args.arch == "mlp" else CNN)(len(classes)).to(device)
    if device == "cuda":
        model = model.to(memory_format=torch.channels_last)  # ~30% faster convs on GPU
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * -(-len(tr_idx) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps,
                                                pct_start=0.1)

    setup_mlflow()
    run_name = args.run_name or f"{args.arch}{'-aug' if args.augment else ''}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "arch": args.arch, "augment": args.augment, "epochs": args.epochs,
            "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed,
            "n_train": len(tr_idx), "n_test": len(te_idx), "n_classes": len(classes),
            "n_params": sum(p.numel() for p in model.parameters()),
            "device": device, "data": args.data.name,
        })

        start = time.time()
        for epoch in range(args.epochs):
            model.train()
            total, correct, loss_sum = 0, torch.zeros((), device=device), torch.zeros((), device=device)
            t0 = time.time()
            for xc, yc in chunks(X, y, rng.permutation(tr_idx), device):
                order = torch.randperm(len(yc), device=device)
                for i in range(0, len(order), args.batch_size):
                    b = order[i:i + args.batch_size]
                    xb, yb = xc[b].float() / 255, yc[b]
                    if args.augment:
                        xb = augment(xb)
                    with autocast(device):
                        logits = model(xb)
                        loss = F.cross_entropy(logits, yb)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    sched.step()
                    loss_sum += loss.detach() * len(b)
                    correct += (logits.argmax(1) == yb).sum()
                    total += len(b)
            ev = evaluate(model, X, y, te_idx, device)
            test_acc = float((ev["pred"] == ev["y"]).mean())
            train_loss, train_acc = loss_sum.item() / total, correct.item() / total
            mlflow.log_metrics({"train_loss": train_loss, "train_accuracy": train_acc,
                                "test_accuracy_epoch": test_acc}, step=epoch)
            print(f"epoch {epoch + 1:2d}/{args.epochs}  loss {train_loss:.4f}  "
                  f"train_acc {train_acc:.4f}  test_acc {test_acc:.4f}  "
                  f"({total / (time.time() - t0):,.0f} img/s)", flush=True)

        metrics = {
            "test_accuracy": float((ev["pred"] == ev["y"]).mean()),
            "test_macro_f1": float(f1_score(ev["y"], ev["pred"], average="macro")),
            "test_top3_accuracy": float((ev["top3"] == ev["y"][:, None]).any(1).mean()),
            "test_log_loss": float(-np.log(ev["p_true"] + 1e-12).mean()),
            "train_time_s": time.time() - start,
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log_class_report(ev, classes, tmp)
            onnx_path = tmp / "model.onnx"
            proto = export_onnx(model, classes, onnx_path)
            metrics["cpu_latency_ms"] = cpu_latency_ms(onnx_path)
            example = X[te_idx[:2]].astype(np.float32) / 255
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            signature = infer_signature(example, sess.run(None, {"pixels": example})[0])
            # One self-contained .onnx file: the API serves exactly this file.
            mlflow.onnx.log_model(proto, name="model", signature=signature,
                                  save_as_external_data=False)

        mlflow.log_metrics(metrics)
        print(json.dumps(metrics, indent=2))
    return run.info.run_id


if __name__ == "__main__":
    main()
