#!/usr/bin/env python3
"""Map every code hash frozen in a plan/addendum to the git commits that contain it.

Run on the author's machine (it needs the git history of both worktrees). Output:
``provenance/code_hash_map.csv``. Two kinds of frozen hash exist:

* per-file hashes (``<sha256>  <path>`` lines inside PLAN*.md / ADDENDUM*.md / *.sha256);
* aggregate hashes of the CIFAR-10 campaign (``CODE.sha256``, ``X1_CODE.sha256``,
  ``X5_CODE.sha256``): SHA-256 over ``src/**/*.py`` (sorted) followed by the job runner(s).

For each per-file hash the script lists the commits (on either branch) whose version of the
file has that SHA-256, and whether the archived commit under ``code/`` is one of them. A file
whose frozen version predates the archived commit is expected for early studies (the code kept
evolving); the earliest matching commit is then the one to check out.

Usage (from the deposit root):
    python scripts/map_code_hashes.py --p1 ../fl-fedmed-p1 --lr ../fl-fedmed-p1-lr
"""
import argparse
import csv
import glob
import hashlib
import os
import re
import subprocess
import tarfile

LINE = re.compile(r"^([0-9a-f]{64})\s+(\S+)\s*$")


def git(wt, *args, binary=False):
    out = subprocess.run(["git", "-C", wt, *args], capture_output=True, check=False)
    return out.stdout if binary else out.stdout.decode().strip()


def frozen_hashes(root):
    docs = sorted(glob.glob(f"{root}/results/**/*.md", recursive=True) +
                  glob.glob(f"{root}/results/**/*.sha256", recursive=True))
    for doc in docs:
        with open(doc, errors="replace") as f:
            for line in f:
                m = LINE.match(line.strip())
                if not m:
                    continue
                h, path = m.groups()
                path = path.lstrip("./")
                if path.startswith("results/") or path.endswith((".md", ".h5")) or "/" not in path:
                    continue  # documents and model weights are hashed, not code
                yield os.path.relpath(doc, root), path, h


def commits_with(wt, path, h, cache):
    key = (wt, path)
    if key not in cache:
        revs = git(wt, "log", "--all", "--format=%h", "--", path).split()
        cache[key] = {c: hashlib.sha256(git(wt, "show", f"{c}:{path}", binary=True)).hexdigest()
                      for c in revs}
    return [c for c, v in cache[key].items() if v == h]


def archived_files(root):
    out = {}
    for tgz in sorted(glob.glob(f"{root}/code/*.tar.gz")):
        with tarfile.open(tgz) as t:
            for m in t.getmembers():
                if m.isfile():
                    rel = m.name.split("/", 1)[1]
                    out.setdefault(rel, {})[os.path.basename(tgz)] = \
                        hashlib.sha256(t.extractfile(m).read()).hexdigest()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1", required=True)
    ap.add_argument("--lr", required=True)
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    trees = [os.path.abspath(a.p1), os.path.abspath(a.lr)]
    arch = archived_files(a.root)
    cache, rows = {}, []
    for doc, path, h in frozen_hashes(a.root):
        matches = sorted({c for wt in trees for c in commits_with(wt, path, h, cache)})
        in_arch = sorted(k for k, v in arch.get(path, {}).items() if v == h)
        rows.append({"frozen_in": doc, "file": path, "sha256": h,
                     "matching_commits": " ".join(matches),
                     "matches_archive": " ".join(in_arch) or "no",
                     "status": "ok" if in_arch else ("earlier commit" if matches else "NOT FOUND")})
    with open(f"{a.root}/provenance/code_hash_map.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    n = {s: sum(r["status"] == s for r in rows) for s in ("ok", "earlier commit", "NOT FOUND")}
    print(f"{len(rows)} frozen per-file hashes: {n}")


if __name__ == "__main__":
    main()
