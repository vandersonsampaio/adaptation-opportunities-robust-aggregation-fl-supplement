#!/usr/bin/env python3
"""Collect the P1 supplementary material from the two experiment worktrees.

This script is run once, on the author's machine, to assemble the deposit. It is kept in
the deposit so that the assembly itself can be audited: every copied file is listed in
``provenance/sources.csv`` with the worktree, branch and commit it came from and its SHA-256.

Nothing is transformed here. Files are copied byte for byte, keeping the relative path they
had in the code repository (``results/p1_campaign/...``, ``results/p1_parity/...``), so the
analysis scripts in ``code/`` find them where they expect them.

Excluded on purpose: per-job stderr logs (TensorFlow start-up noise, ~17 MB), process-group
ids and dispatcher slot files. Job start/end times are kept in the
dispatcher logs (``*dispatch*.log``, and ``run.log``/``chain.log`` of the MNIST runners).

Usage (from the deposit root):
    python scripts/collect_sources.py --p1 ../fl-fedmed-p1 --lr ../fl-fedmed-p1-lr \
        --code-commit-lr b2101d2
"""
import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys

# (worktree key, path relative to the worktree). Directories are copied recursively.
SOURCES = [
    # CIFAR-10: frozen campaign, X1 and X5 (branch p1/global-lr)
    ("lr", "results/p1_campaign"),
    ("lr", "results/p1_cifar10"),
    # MNIST and the CIFAR-10 calibration studies (branch p1/segunda-submissao)
    ("p1", "results/p1_plan"),
    ("p1", "results/p1_audit"),
    ("p1", "results/p1_invariance"),
    ("p1", "results/p1_g0_probe"),
    ("p1", "results/p1_parity"),
    ("p1", "results/p1_tables"),
    ("p1", "results/p1_e4a"),
    # first-submission MNIST runs (native server steps, final round), read by audit_mnist.py,
    # analyze_parity.py and analyze_gradf_ablation.py for the regression and native-steps arms
    ("p1", "results/tables/exp9_dominance_grid_10seeds_ALL_root100_raw.csv"),
    ("p1", "results/tables/exp9_dominance_grid_10seeds_root3000_raw.csv"),
    ("p1", "results/tables/exp9_dominance_grid_10seeds_root50_raw.csv"),
    ("p1", "results/tables/exp9_nonfltrust_extraseeds_raw.csv"),
    ("p1", "results/tables/exp10_FULL_variantb_raw.csv"),
    ("p1", "results/tables/exp10_FULL_varianta_fedstrategist_raw.csv"),
    ("p1", "results/tables/exp10_passo_zero_combined_raw.csv"),
    # AdaAggRL pretrained extractors (SHA-256 recorded in checks/SUMMARY.md and mnist_trailing/ADDENDUM_2.md);
    # the CIFAR-10 one is not tracked in git, so this deposit is its only public copy
    ("lr", "results/models/adaaggrl_pretrained_extractor_cifar10.weights.h5"),
    ("lr", "results/models/adaaggrl_pretrained_extractor_mnist.weights.h5"),
]

DISPATCH_LOGS = {"run.log", "chain.log"}  # job-level start/end lines of the MNIST runners
EXCLUDE_DIRS = {"logs", "__pycache__"}
EXCLUDE_NAMES = {"chain.pgid", "waiter.log"}  # empty `done` markers are kept: the analysis scripts require them
EXCLUDE_SUFFIXES = (".pgid", ".pyc")
EXCLUDE_CONTAINS = (".slots.",)

# Code paths archived from each commit (git archive, byte-identical to the pushed commit).
CODE_PATHS = ["src", "scripts", "config", "tests", "requiriments.txt", "setup.py",
              "pytest.ini", "LICENSE", "README.md", "data/download_datasets.py"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(worktree, *args):
    return subprocess.check_output(["git", "-C", worktree, *args], text=True).strip()


def keep(name, rel):
    if name in EXCLUDE_NAMES or name.endswith(EXCLUDE_SUFFIXES):
        return False
    if any(s in name for s in EXCLUDE_CONTAINS):
        return False
    # per-job logs are excluded; dispatcher logs (start/end times) are kept
    if name.endswith((".log", ".out")) and "dispatch" not in name and name not in DISPATCH_LOGS:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1", required=True, help="worktree of branch p1/segunda-submissao")
    ap.add_argument("--lr", required=True, help="worktree of branch p1/global-lr")
    ap.add_argument("--code-commit-p1", default="HEAD",
                    help="commit of p1/segunda-submissao to archive under code/")
    ap.add_argument("--code-commit-lr", default="HEAD",
                    help="commit of p1/global-lr to archive under code/ (b2101d2 is the last one "
                         "that reproduces the frozen campaign, X1 and X5 code hashes)")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    trees = {"p1": os.path.abspath(args.p1), "lr": os.path.abspath(args.lr)}
    meta = {}
    for key, wt in trees.items():
        dirty = git(wt, "status", "--porcelain", "--untracked-files=no")
        meta[key] = {"branch": git(wt, "rev-parse", "--abbrev-ref", "HEAD"),
                     "commit": git(wt, "rev-parse", "HEAD"), "dirty": bool(dirty)}
        if dirty:
            sys.exit(f"refused: tracked files modified in {wt}")

    rows = []
    for key, rel in SOURCES:
        src_root = os.path.join(trees[key], rel)
        walk = ([(os.path.dirname(src_root), [], [os.path.basename(src_root)])]
                if os.path.isfile(src_root) else os.walk(src_root))
        for dirpath, dirnames, filenames in walk:
            dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS)
            for name in sorted(filenames):
                src = os.path.join(dirpath, name)
                relpath = os.path.relpath(src, trees[key])
                if not keep(name, relpath):
                    continue
                dst = os.path.join(args.out, relpath)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
                tracked = subprocess.run(["git", "-C", trees[key], "ls-files", "--error-unmatch",
                                          relpath], capture_output=True).returncode == 0
                rows.append({"path": relpath, "source_branch": meta[key]["branch"],
                             "source_commit": meta[key]["commit"], "tracked_in_git": tracked,
                             "sha256": sha256(dst), "bytes": os.path.getsize(dst)})

    os.makedirs(os.path.join(args.out, "code"), exist_ok=True)
    for key, wt in trees.items():
        c = git(wt, "rev-parse", getattr(args, f"code_commit_{key}"))
        name = f"fl-gradf_{meta[key]['branch'].replace('/', '-')}_{c[:7]}.tar.gz"
        dst = os.path.join(args.out, "code", name)
        paths = [p for p in CODE_PATHS if subprocess.run(
            ["git", "-C", wt, "cat-file", "-e", f"{c}:{p}"], capture_output=True).returncode == 0]
        with open(dst, "wb") as f:
            subprocess.run(["git", "-C", wt, "archive", "--format=tar.gz",
                            f"--prefix=fl-gradf-{c[:7]}/", c, *paths], stdout=f, check=True)
        rows.append({"path": f"code/{name}", "source_branch": meta[key]["branch"],
                     "source_commit": c, "tracked_in_git": True,
                     "sha256": sha256(dst), "bytes": os.path.getsize(dst)})

    os.makedirs(os.path.join(args.out, "provenance"), exist_ok=True)
    with open(os.path.join(args.out, "provenance", "sources.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} files; " + "; ".join(f"{k}={v['branch']}@{v['commit'][:7]}"
                                             for k, v in meta.items()))
    untracked = sum(not r["tracked_in_git"] for r in rows)
    print(f"{untracked} copied files are not tracked in git (listed in provenance/sources.csv)")


if __name__ == "__main__":
    main()
