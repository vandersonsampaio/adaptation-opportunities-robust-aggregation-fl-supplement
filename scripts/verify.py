#!/usr/bin/env python3
"""Integrity checks for the deposit. Needs only the deposit itself (no git, no network).

1. ``manifest.csv``: every listed file exists and has the listed SHA-256 (``--write`` rebuilds it).
2. Frozen documents: every ``*.sha256`` file under ``results/`` whose lines name a document
   (``<hash>  <path>``) matches the document as deposited.
3. Code: the aggregate hashes frozen for the CIFAR-10 campaign (``CODE.sha256``), X1
   (``X1_CODE.sha256``) and X5 (``X5_CODE.sha256``) are recomputed from the archived code
   ``code/fl-gradf_p1-global-lr_*.tar.gz`` with the same recipe as the job runners
   (SHA-256 over sorted ``src/**/*.py`` followed by the runner files).
4. Run outputs: every CIFAR-10 run JSON records the frozen code hash of its block.

Usage (from the deposit root):  python scripts/verify.py [--write]
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import sys
import tarfile

EXCLUDE_FROM_MANIFEST = {"manifest.csv"}
LINE = re.compile(r"^([0-9a-f]{64})\s+(\S+)\s*$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def all_files():
    for dirpath, dirnames, filenames in os.walk("."):
        dirnames[:] = sorted(d for d in dirnames if d not in (".git", "__pycache__"))
        for n in sorted(filenames):
            p = os.path.relpath(os.path.join(dirpath, n), ".")
            if p not in EXCLUDE_FROM_MANIFEST:
                yield p


def manifest(write):
    if write:
        with open("manifest.csv", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["path", "bytes", "sha256"])
            for p in all_files():
                w.writerow([p, os.path.getsize(p), sha256(p)])
        print("manifest.csv written")
    bad = 0
    with open("manifest.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if not os.path.exists(r["path"]) or sha256(r["path"]) != r["sha256"]:
            bad += 1
            print("  MISMATCH", r["path"])
    listed = {r["path"] for r in rows}
    extra = [p for p in all_files() if p not in listed]
    print(f"[1] manifest: {len(rows)} files, {bad} mismatches, {len(extra)} unlisted")
    return bad == 0 and not extra


def frozen_docs():
    ok = bad = 0
    for sf in sorted(glob.glob("results/**/*.sha256", recursive=True)):
        base = os.path.dirname(sf)
        with open(sf) as f:
            for line in f:
                m = LINE.match(line.strip())
                if not m or not m.group(2).endswith(".md"):
                    continue
                h, p = m.groups()
                cands = [p, os.path.join(base, p), os.path.join(base, os.path.basename(p))]
                path = next((c for c in cands if os.path.exists(c)), None)
                if path and sha256(path) == h:
                    ok += 1
                else:
                    bad += 1
                    print(f"  MISMATCH {sf}: {p}")
    print(f"[2] frozen documents: {ok} match, {bad} mismatch")
    return bad == 0


def code_hashes():
    tgz = sorted(glob.glob("code/fl-gradf_p1-global-lr_*.tar.gz"))
    if not tgz:
        print("[3] code: archive not found")
        return False
    with tarfile.open(tgz[0]) as t:
        files = {m.name.split("/", 1)[1]: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
    src = sorted(p for p in files if p.startswith("src/") and p.endswith(".py"))
    recipes = {"CODE.sha256": ["scripts/p1/campaign_job.py"],
               "X1_CODE.sha256": ["scripts/p1/campaign_job.py", "scripts/p1/x1_job.py"],
               "X5_CODE.sha256": ["scripts/p1/campaign_job.py", "scripts/p1/x1_job.py", "scripts/p1/x5_job.py"]}
    ok = True
    frozen = {}
    for name, runners in recipes.items():
        h = hashlib.sha256()
        for p in src + runners:
            h.update(files[p])
        with open(f"results/p1_campaign/{name}") as f:
            frozen[name] = f.read().split()[0]
        match = h.hexdigest() == frozen[name]
        ok &= match
        print(f"[3] {name}: frozen {frozen[name][:12]}…, recomputed from {os.path.basename(tgz[0])}: "
              f"{'MATCH' if match else 'DIFFERS ' + h.hexdigest()[:12]}")
    return ok, frozen


def run_hashes(frozen):
    want = {"e": frozen["CODE.sha256"], "x1": frozen["X1_CODE.sha256"], "x5": frozen["X5_CODE.sha256"]}
    bad = n = 0
    for p in glob.glob("results/p1_campaign/*/raw/*.json"):
        block = p.split("/")[2]
        with open(p) as f:
            d = json.load(f)
        key = "x1" if block.startswith("x1") else "x5" if block.startswith("x5") else "e"
        n += 1
        if d.get("code_sha256") != want[key] or (key != "e" and d.get("campaign_code_sha256") not in (None, want["e"])):
            bad += 1
    print(f"[4] run outputs: {n} CIFAR-10 runs, {bad} with a code hash other than their block's")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="rebuild manifest.csv before checking")
    a = ap.parse_args()
    r1 = manifest(a.write)
    r2 = frozen_docs()
    r3, frozen = code_hashes()
    r4 = run_hashes(frozen)
    print("ALL OK" if all((r1, r2, r3, r4)) else "SOME CHECKS FAILED")
    sys.exit(0 if all((r1, r2, r3, r4)) else 1)


if __name__ == "__main__":
    main()
