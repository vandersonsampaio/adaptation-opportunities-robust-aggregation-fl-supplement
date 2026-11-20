#!/usr/bin/env python3
"""Record the SHA-256 and sample counts of the data partitions used by P1.

Run once on the author's machine (the partitions are not redistributed). Output:
``provenance/data_partitions.csv`` with one row per file of the non-IID partitions
(alpha_Dir 0.5 = ``non_iid``, 0.1, 0.05) of MNIST and CIFAR-10: 10 client shards and the server
pool (``server_val``) from which the FLTrust root is subsampled. The IID partitions are not used.
Anyone who rebuilds the partitions with ``data/download_datasets.py`` can compare against it.

Usage (from the deposit root):
    python scripts/hash_partitions.py --data ../fl-fedmed/data/processed
"""
import argparse
import csv
import hashlib
import os

import numpy as np

PARTS = ("non_iid", "non_iid_a0.1", "non_iid_a0.05")
ALPHA = {"non_iid": 0.5, "non_iid_a0.1": 0.1, "non_iid_a0.05": 0.05}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    rows = []
    for ds in ("mnist", "cifar10"):
        for part in PARTS:
            base = os.path.join(a.data, ds, part)
            for shard in sorted(os.listdir(base)):
                for dirpath, _, files in os.walk(os.path.join(base, shard)):
                    for name in sorted(files):
                        p = os.path.join(dirpath, name)
                        n = ""
                        if name.endswith(".npy"):
                            n = int(np.load(p, mmap_mode="r").shape[0])
                        rows.append({"dataset": ds, "alpha_dir": ALPHA[part], "partition": part, "shard": shard,
                                     "file": os.path.relpath(p, os.path.join(a.data, ds, part, shard)),
                                     "n_rows": n, "bytes": os.path.getsize(p), "sha256": sha256(p)})
    with open("provenance/data_partitions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} files hashed")


if __name__ == "__main__":
    main()
