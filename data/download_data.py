"""Download Google's Quick, Draw! dataset (28x28 bitmaps, all 345 classes).

Each class file on Google Cloud Storage is a raw .npy array of shape (N, 784),
uint8. We read each .npy header, then use HTTP Range requests to fetch only the
rows we need, in parallel, written straight into one array on disk.

    python data/download_data.py                          # training data, 50k/class
    python data/download_data.py --per-class 200 --out data/quickdraw_ci   # quick CI subset
    python data/download_data.py --classes airplane,apple,bicycle,cat,clock,fish,house,star,tree,umbrella \
        --per-class 15000 --out data/quickdraw10          # the 10 classes of the served model

Output directory (default data/quickdraw/):
    X.npy         uint8 (n_samples, 784)   white strokes (255) on black (0)
    y.npy         int64 (n_samples,)       index into classes.json
    classes.json  class names, alphabetical
"""
import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests

BUCKET = "quickdraw_dataset"
PREFIX = "full/numpy_bitmap/"
LIST_URL = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
FILE_URL = f"https://storage.googleapis.com/{BUCKET}/{PREFIX}{{}}.npy"
ROW_BYTES = 28 * 28
DEFAULT_OUT = Path(__file__).parent / "quickdraw"

session = requests.Session()


def list_classes() -> list[str]:
    names, token = [], None
    while True:
        params = {"prefix": PREFIX, "fields": "items(name),nextPageToken"}
        if token:
            params["pageToken"] = token
        page = session.get(LIST_URL, params=params, timeout=30).json()
        names += [i["name"][len(PREFIX):-4] for i in page.get("items", [])
                  if i["name"].endswith(".npy")]
        token = page.get("nextPageToken")
        if not token:
            return sorted(names)


def read_header(name: str) -> tuple[int, int]:
    """Return (number of drawings, byte offset of the data) for a class file."""
    resp = session.get(FILE_URL.format(quote(name)), headers={"Range": "bytes=0-1023"}, timeout=30)
    resp.raise_for_status()
    buf = io.BytesIO(resp.content)
    version = np.lib.format.read_magic(buf)
    read = (np.lib.format.read_array_header_1_0 if version == (1, 0)
            else np.lib.format.read_array_header_2_0)
    shape, _, dtype = read(buf)
    if dtype != np.uint8 or shape[1] != ROW_BYTES:
        raise ValueError(f"{name}: unexpected array {shape} {dtype}")
    return shape[0], buf.tell()


def fetch_rows(name: str, data_start: int, first: int, n: int, attempts: int = 5) -> np.ndarray:
    start = data_start + first * ROW_BYTES
    end = start + n * ROW_BYTES - 1
    for attempt in range(1, attempts + 1):
        try:
            resp = session.get(FILE_URL.format(quote(name)),
                               headers={"Range": f"bytes={start}-{end}"}, timeout=600)
            resp.raise_for_status()
            if len(resp.content) != n * ROW_BYTES:
                raise ValueError(f"{name}: got {len(resp.content)} bytes, "
                                 f"expected {n * ROW_BYTES}")
            return np.frombuffer(resp.content, dtype=np.uint8).reshape(n, ROW_BYTES)
        except (requests.RequestException, ValueError) as err:
            if attempt == attempts:
                raise
            print(f"  {name}: attempt {attempt} failed ({err}), retrying")
            time.sleep(5 * attempt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-class", type=int, default=50000)
    parser.add_argument("--offset", type=int, default=0,
                        help="skip the first N drawings of each class (unseen samples)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--classes", help="comma-separated subset, e.g. cat,house (default: all)")
    args = parser.parse_args()

    classes = list_classes()
    if args.classes:
        wanted = {c.strip() for c in args.classes.split(",")}
        if unknown := wanted - set(classes):
            raise SystemExit(f"unknown classes: {', '.join(sorted(unknown))}")
        classes = [c for c in classes if c in wanted]
    with ThreadPoolExecutor(args.workers) as pool:
        headers = list(pool.map(read_header, classes))
    counts = [max(0, min(args.per_class, total - args.offset)) for total, _ in headers]
    starts = np.concatenate([[0], np.cumsum(counts)])
    print(f"{len(classes)} classes, {starts[-1]:,} drawings "
          f"({starts[-1] * ROW_BYTES / 1e9:.1f} GB)")

    args.out.mkdir(parents=True, exist_ok=True)
    X = np.lib.format.open_memmap(args.out / "X.npy", mode="w+", dtype=np.uint8,
                                  shape=(int(starts[-1]), ROW_BYTES))

    def download(k: int) -> None:
        if counts[k]:
            X[starts[k]:starts[k + 1]] = fetch_rows(classes[k], headers[k][1],
                                                    args.offset, counts[k])

    with ThreadPoolExecutor(args.workers) as pool:
        for done, _ in enumerate(pool.map(download, range(len(classes))), 1):
            if done % 25 == 0 or done == len(classes):
                print(f"  {done}/{len(classes)} classes")
    X.flush()
    del X
    np.save(args.out / "y.npy", np.repeat(np.arange(len(classes), dtype=np.int64), counts))
    (args.out / "classes.json").write_text(json.dumps(classes, indent=0) + "\n")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
