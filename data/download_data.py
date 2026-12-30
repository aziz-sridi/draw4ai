"""Download a subset of Google's Quick, Draw! dataset (28x28 bitmaps).

Each class file on Google Cloud Storage is a raw .npy array of shape (N, 784),
uint8. We read the .npy header, then use an HTTP Range request to fetch only the
first `--per-class` rows, so the full ~100 MB per class is never downloaded.

    python data/download_data.py                      # training data
    python data/download_data.py --per-class 20 --offset 15000 --out tests/samples.npz
                                                      # unseen drawings for the API tests

Output: data/quickdraw.npz with
    X       uint8 (n_samples, 784)   white strokes (255) on black (0)
    y       int64 (n_samples,)       index into `classes`
    classes str   (n_classes,)
"""
import argparse
import io
from pathlib import Path

import numpy as np
import requests

CLASSES = [
    "airplane", "apple", "bicycle", "cat", "clock",
    "fish", "house", "star", "tree", "umbrella",
]
BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"
ROW_BYTES = 28 * 28
DEFAULT_OUT = Path(__file__).parent / "quickdraw.npz"


def fetch_class(name: str, n: int, offset: int = 0) -> np.ndarray:
    url = BASE_URL.format(requests.utils.quote(name))
    head = requests.get(url, headers={"Range": "bytes=0-1023"}, timeout=30)
    head.raise_for_status()
    buf = io.BytesIO(head.content)
    version = np.lib.format.read_magic(buf)
    read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                   else np.lib.format.read_array_header_2_0)
    shape, _, dtype = read_header(buf)
    if dtype != np.uint8 or shape[1] != ROW_BYTES:
        raise ValueError(f"{name}: unexpected array {shape} {dtype}")
    n = min(n, shape[0] - offset)
    start = buf.tell() + offset * ROW_BYTES  # data begins right after the header
    end = start + n * ROW_BYTES - 1
    resp = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
    resp.raise_for_status()
    if len(resp.content) != n * ROW_BYTES:
        raise ValueError(f"{name}: got {len(resp.content)} bytes, expected {n * ROW_BYTES}")
    return np.frombuffer(resp.content, dtype=np.uint8).reshape(n, ROW_BYTES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-class", type=int, default=15000)
    parser.add_argument("--offset", type=int, default=0,
                        help="skip the first N drawings of each class (unseen samples)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    xs, ys = [], []
    for idx, name in enumerate(CLASSES):
        x = fetch_class(name, args.per_class, args.offset)
        xs.append(x)
        ys.append(np.full(len(x), idx, dtype=np.int64))
        print(f"{name:10s} {len(x):6d} drawings")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=np.concatenate(xs), y=np.concatenate(ys),
                        classes=np.array(CLASSES))
    print(f"saved {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
