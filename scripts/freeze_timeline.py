#!/usr/bin/env python3
"""Timeline of each frozen plan/addendum against the runs it governs.

Run once on the author's machine at collection time (it reads file modification times and the
local git reflog, neither of which survives a Zenodo upload). Output:
``provenance/freeze_timeline.csv``.

Columns, from weakest to strongest evidence of "frozen before the runs":
* ``declared_freeze``: what the document or its .sha256 file says (self-declared);
* ``doc_mtime``: modification time of the document in the worktree (local, self-attested);
* ``first_commit``: first local commit containing the document (author date; local);
* ``first_push``: first push of a commit containing it to the public remote, from the local
  reflog of the remote-tracking branch (the earliest timestamp held by a third party, GitHub);
* ``first_run``: first job start in the dispatcher log of the governed runs, or, when no
  dispatcher log exists, the earliest modification time of their outputs (an upper bound).

Usage (from the deposit root):
    python scripts/freeze_timeline.py --p1 ../fl-fedmed-p1 --lr ../fl-fedmed-p1-lr
"""
import argparse
import csv
import datetime as dt
import glob
import os
import re
import subprocess

# document -> (worktree key, governed outputs: dispatcher log or output glob)
GOVERNED = {
    "results/p1_campaign/PREREGISTRATION.md": ("lr", "log:results/p1_campaign/dispatch.log"),
    "results/p1_campaign/ADDENDUM_1.md": ("lr", "log:results/p1_campaign/dispatch.log"),
    "results/p1_campaign/ADDENDUM_2.md": ("lr", "log:results/p1_campaign/x1_dispatch.log"),
    "results/p1_campaign/ADDENDUM_3.md": ("lr", "log:results/p1_campaign/x5_dispatch.log"),
    "results/p1_parity/mnist_trailing/ADDENDUM.md": ("p1", "log:results/p1_parity/mnist_trailing/run.log"),
    "results/p1_parity/mnist_trailing/ADDENDUM_2.md": ("p1", "glob:results/p1_parity/mnist_trailing/mnist_adaaggrl/raw/**/*.csv"),
    "results/p1_parity/mnist_trailing/ADDENDUM_3.md": ("p1", "glob:results/p1_parity/mnist_trailing/mnist_hardened/raw/*.csv"),
    "results/p1_e4a/PLAN.md": ("p1", "glob:results/p1_e4a/raw/**/*.csv"),
    "results/p1_parity/PLAN.md": ("p1", "glob:results/p1_parity/mnist_fixed/raw/**/*.csv"),
    "results/p1_parity/gradf_repeat/PLAN.md": ("p1", "glob:results/p1_parity/gradf_repeat/raw/*.json"),
    "results/p1_parity/gradf_ablation/PLAN.md": ("p1", "glob:results/p1_parity/gradf_ablation/raw/*.json"),
    "results/p1_parity/gradf_layer2/PLAN.md": ("p1", "glob:results/p1_parity/gradf_layer2/raw/*.json"),
    "results/p1_parity/gradf_layer2/step/ADDENDUM.md": ("p1", "glob:results/p1_parity/gradf_layer2/step/raw/**/*"),
    "results/p1_parity/cifar_step_pilot/ADDENDUM.md": ("p1", "glob:results/p1_parity/cifar_step_pilot/raw/**/*"),
    "results/p1_parity/cifar_factor_sweep/ADDENDUM.md": ("p1", "glob:results/p1_parity/cifar_factor_sweep/raw/**/*"),
    "results/p1_parity/lr_tuning/ADDENDUM.md": ("p1", "glob:results/p1_parity/lr_tuning/raw/**/*"),
    "results/p1_parity/factor_attack_check/ADDENDUM.md": ("p1", "glob:results/p1_parity/factor_attack_check/raw/**/*"),
}


def git(wt, *a):
    return subprocess.run(["git", "-C", wt, *a], capture_output=True, text=True).stdout.strip()


def mtime(p):
    return dt.datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%d %H:%M:%S")


def declared(wt, doc):
    sf = os.path.splitext(os.path.join(wt, doc))[0] + ".sha256"
    for path in (sf, os.path.join(wt, doc)):
        if os.path.exists(path):
            with open(path, errors="replace") as f:
                for line in f:
                    m = re.search(r"(frozen|registered|FROZEN on)\s*(\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2}(?::\d{2})?)?)", line)
                    if m:
                        return m.group(2)
    return ""


def first_push(wt, commit, branch):
    for line in reversed(git(wt, "reflog", "show", f"origin/{branch}", "--date=iso").splitlines()):
        m = re.match(r"(\w+) \S+@\{([^}]+)\}: update by push", line)
        if m and subprocess.run(["git", "-C", wt, "merge-base", "--is-ancestor", commit, m.group(1)]).returncode == 0:
            return m.group(2)[:19]
    return "not pushed from this machine"


def first_run(wt, spec):
    kind, target = spec.split(":", 1)
    if kind == "log":
        with open(os.path.join(wt, target)) as f:
            for line in f:
                if " START " in line or "DISPATCH_START" in line:
                    return line[:19], "dispatcher log"
        return "", ""
    files = [p for p in glob.glob(os.path.join(wt, target), recursive=True) if os.path.isfile(p)]
    return (min(mtime(p) for p in files), "earliest output mtime (upper bound)") if files else ("", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1", required=True)
    ap.add_argument("--lr", required=True)
    a = ap.parse_args()
    trees = {"p1": os.path.abspath(a.p1), "lr": os.path.abspath(a.lr)}
    rows = []
    for doc, (key, spec) in GOVERNED.items():
        wt = trees[key]
        branch = git(wt, "rev-parse", "--abbrev-ref", "HEAD")
        c = git(wt, "log", "--diff-filter=A", "--format=%h %ad", "--date=iso", "--", doc).splitlines()
        commit, cdate = (c[-1].split(" ", 1) if c else ("", ""))
        run, run_src = first_run(wt, spec)
        rows.append({"document": doc, "declared_freeze": declared(wt, doc), "doc_mtime": mtime(os.path.join(wt, doc)),
                     "first_commit": commit, "first_commit_date": cdate[:19],
                     "first_push": first_push(wt, commit, branch) if commit else "",
                     "first_run": run, "first_run_source": run_src})
    for r in rows:
        r["mtime_before_first_run"] = bool(r["first_run"]) and r["doc_mtime"] < r["first_run"]
        r["commit_before_first_run"] = bool(r["first_run"]) and r["first_commit_date"] < r["first_run"]
        r["push_before_first_run"] = bool(r["first_run"]) and r["first_push"][:4].isdigit() and r["first_push"] < r["first_run"]
    with open("provenance/freeze_timeline.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['document'][8:]:<50} mtime<run {str(r['mtime_before_first_run']):<5} "
              f"commit<run {str(r['commit_before_first_run']):<5} push<run {r['push_before_first_run']}")


if __name__ == "__main__":
    main()
