"""
把 hf-mirror 下载的 CIFAR-10 parquet 转成本地 npz 缓存（torchvision 原始 pickle 格式在国内下不动）。

输入: datasets/raw/train.parquet, test.parquet
输出: datasets/cifar10_local.npz
  train_data / test_data : (N, 3072) uint8，通道序 R|G|B，每通道 32x32 行优先
  train_labels / test_labels : (N,) int64
"""
import io
import pathlib

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def parquet_to_array(path):
    table = pq.read_table(path)
    rows = table.to_pylist()
    n = len(rows)
    data = np.zeros((n, 3072), dtype=np.uint8)
    labels = np.zeros(n, dtype=np.int64)
    for i, row in enumerate(rows):
        img = Image.open(io.BytesIO(row["img"]["bytes"])).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)  # HWC (32,32,3)
        arr = arr.transpose(2, 0, 1)            # CHW (3,32,32)
        data[i] = arr.reshape(-1)
        labels[i] = row["label"]
    return data, labels


def main():
    base = pathlib.Path(__file__).resolve().parents[1]
    raw = base / "datasets" / "raw"
    tr_d, tr_l = parquet_to_array(raw / "train.parquet")
    te_d, te_l = parquet_to_array(raw / "test.parquet")
    out = base / "datasets" / "cifar10_local.npz"
    np.savez_compressed(
        out,
        train_data=tr_d,
        train_labels=tr_l,
        test_data=te_d,
        test_labels=te_l,
    )
    print(f"saved {out}  train {tr_d.shape}  test {te_d.shape}")


if __name__ == "__main__":
    main()
