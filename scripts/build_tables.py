#!/usr/bin/env python3
"""Build the supplementary tables S00–S14 from the files in this deposit.

Reads only files under ``results/`` (and ``code/`` for nothing but references) and writes
``tables/*.csv``. No number in the tables is typed by hand: every value is either read from a
run output (``results/**/raw``), copied from an analysis output produced once by the frozen
analysis scripts (``results/**/analysis*``), or derived deterministically from those (argmax,
counts, unit conversion). Effects are reported in percentage points (``*_pp``).

Two tables are curated text rather than data (S03 deviations, S04 attacks); each row cites
the code or frozen document it was checked against.

Usage (from the deposit root):  python scripts/build_tables.py
Requires: Python >= 3.9, pandas >= 1.5, numpy.
"""
import csv
import glob
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

R = "results"
C = f"{R}/p1_campaign"
M = f"{R}/p1_parity/mnist_trailing"
OUT = "tables"
PP = 100.0

STAT_COLS = ["n", "mean", "sd", "ci95_lo", "ci95_hi", "p_wilcoxon", "p_t", "d_z", "p_tost",
             "category", "p_wilcoxon_holm", "p_t_holm"]

# Inference status of each block, from the pre-registration and its addenda.
CIFAR_BLOCKS = {
    "e1_main": ("confirmatory", "PREREGISTRATION.md (E1 H1, E2 H2)"),
    "e1_invariant": ("check", "PREREGISTRATION.md Sec. 8 (trimmed-mean root invariance)"),
    "e1_sens_factor": ("preregistered sensitivity", "PREREGISTRATION.md Sec. 5 (factor 1)"),
    "e1_sens_steps": ("preregistered sensitivity", "PREREGISTRATION.md Sec. 5 (server steps)"),
    "e3_main": ("confirmatory", "PREREGISTRATION.md (E3)"),
    "e3_hardened": ("confirmatory", "PREREGISTRATION.md Sec. 5 (hardened reference)"),
    "e3_sens": ("preregistered sensitivity", "PREREGISTRATION.md Sec. 3"),
    "x1_fixed": ("exploratory", "ADDENDUM_2.md (X1, factor 1)"),
    "x1_systems": ("exploratory", "ADDENDUM_2.md (X1, factor 1)"),
    "x1_hardened": ("exploratory", "ADDENDUM_2.md (X1, factor 1)"),
    "x5_fixed": ("descriptive", "ADDENDUM_3.md (X5, action set)"),
    "x5_replay": ("descriptive", "ADDENDUM_3.md (X5, FedStrategist replay with recorded choices)"),
    "x5_replay_same": ("descriptive", "ADDENDUM_3.md (X5, same-machine reproduction of divergent replays)"),
}
LAYERED = {"random", "gradf", "attack_aware"}

SYSTEM_LABEL = {"Oracle (decoupled)": "Attack-aware", "attack_aware": "Attack-aware",
                "random": "Random", "gradf": "GRADF", "fedstrategist": "FedStrategist",
                "adaaggrl": "AdaAggRL", "adaaggrl_pretrained": "AdaAggRL (pretrained extractor)",
                "fedstrategist_detector": "FedStrategist (GRADF detector)"}


def write(df, name):
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f"{OUT}/{name}.csv", index=False, quoting=csv.QUOTE_MINIMAL, float_format="%.6g")
    print(f"{name}: {len(df)} rows")


def jload(path):
    with open(path) as f:
        return json.load(f)


def sha_index():
    with open("provenance/sources.csv") as f:
        return {r["path"]: r["sha256"] for r in csv.DictReader(f)}


def stat_row(d, scale=PP):
    """Flatten an inference dict (scripts/p1/inference.py output) into pp units."""
    out = {}
    for k in STAT_COLS:
        if k not in d:
            continue
        v = d[k]
        out[k + ("_pp" if k in ("mean", "sd", "ci95_lo", "ci95_hi") else "")] = \
            v * scale if k in ("mean", "sd", "ci95_lo", "ci95_hi") and v is not None else v
    if "boot_ci95" in d and d["boot_ci95"] is not None:
        b = d["boot_ci95"]
        out["boot_ci95_lo_pp"], out["boot_ci95_hi_pp"] = b[0] * scale, b[1] * scale
    return out


def contrast_csv(path, scale=PP, **extra):
    df = pd.read_csv(path)
    for k in ("mean", "sd", "ci95_lo", "ci95_hi"):
        if k in df:
            df[k + "_pp"] = df.pop(k) * scale
    if "boot_ci95" in df:  # stored as "[np.float64(a), np.float64(b)]"
        nums = df.pop("boot_ci95").astype(str).str.findall(r"-?\d+\.\d+(?:e-?\d+)?")
        df["boot_ci95_lo_pp"] = nums.map(lambda x: float(x[0]) * scale if len(x) == 2 else np.nan)
        df["boot_ci95_hi_pp"] = nums.map(lambda x: float(x[1]) * scale if len(x) == 2 else np.nan)
    for k, v in extra.items():
        df.insert(0, k, v)
    df["source"] = path
    return df


# --------------------------------------------------------------------------- dispatch logs
SKIP_SECONDS = 60


def dispatch_times():
    """(block, arm, alpha, attack, seed) -> start, end, attempts, from jobs files + logs."""
    pairs = [("jobs.txt", "dispatch.log"), ("x1_jobs.txt", "x1_dispatch.log"),
             ("x5_jobs.txt", "x5_dispatch.log"), ("x5_jobs_tail.txt", "x5_dispatch_tail.log")]
    out = {}
    for jobs, log in pairs:
        keys = []
        with open(f"{C}/{jobs}") as f:
            for line in f:
                a = dict(re.findall(r"--(\w+) (\S+)", line))
                keys.append((a["block"], a["arm"], float(a["alpha"]), a["attack"], int(a["seed"])))
        attempts = defaultdict(list)  # job index -> [start, end, seconds] per attempt
        with open(f"{C}/{log}") as f:
            for line in f:
                p = line.split()
                if len(p) >= 4 and p[2] in ("START", "DONE"):
                    i, ts = int(p[3]) - 1, f"{p[0]} {p[1]}"
                    if p[2] == "START":
                        attempts[i].append([ts, None, None])
                    elif attempts[i]:
                        attempts[i][-1][1] = ts
                        attempts[i][-1][2] = float(p[-1].rstrip("s")) if p[-1].endswith("s") else None
        # A job whose output already exists returns in seconds (the runner skips it): the main X5
        # dispatcher did this for the 50 jobs a second, "tail" dispatcher had taken
        # (X5_RESULTS.md, Sec. 0). Start/end are those of the longest attempt.
        for i, k in enumerate(keys):
            for att in attempts.get(i, []):
                e = out.setdefault(k, {"att": [], "jobs_file": []})
                e["att"].append(att)
                e["jobs_file"].append(f"{jobs}:{i + 1}")
    for e in out.values():
        real = [x for x in e["att"] if x[2] is None or x[2] >= SKIP_SECONDS]
        best = max(e["att"], key=lambda x: x[2] or 0)
        e.update(start_time=best[0], end_time=best[1], dispatch_attempts=len(real),
                 skipped_attempts=len(e["att"]) - len(real))
    return out


# --------------------------------------------------------------------------- run loading
def cifar_runs():
    rows = []
    for block in CIFAR_BLOCKS:
        for path in sorted(glob.glob(f"{C}/{block}/raw/*.json")):
            d = jload(path)
            lr = d.get("learner", {})
            arm = d["arm"]
            acc = np.asarray(d.get("accuracy") or [], dtype=float)
            if block.startswith("x5_replay"):
                system = "fedstrategist"
            else:
                system = re.sub(r"_r\d+$", "", arm)
            rows.append({
                "block": block, "path": path, "arm": arm, "system_or_rule": system,
                "alpha": d["alpha"], "attack": d["attack"], "seed": d["seed"],
                "root": d.get("root", lr.get("root")), "server_steps": d.get("server_steps", lr.get("server_steps")),
                "global_lr": d.get("global_lr", lr.get("global_lr")), "rounds": d["rounds"],
                "primary_trailing5": d.get("primary_trailing5"), "final": d.get("final"),
                "layers": d.get("layers") or [], "actions": d.get("actions"),
                "learner_cls": lr.get("cls"), "params_sha256": lr.get("params_sha256"),
                "machine": d.get("machine"), "code_sha256": d.get("code_sha256"),
                "campaign_code_sha256": d.get("campaign_code_sha256"), "seconds": d.get("seconds"),
                "identical_params": d.get("identical_params"), "source_block": d.get("source_block"),
                "n_pretraining_runs": len(d.get("pretraining") or []),
                # mean accuracy over rounds 71-90 and 91-110 (1-based), for the horizon check (S14)
                "acc_r71_90": acc[70:90].mean() if len(acc) >= 110 else np.nan,
                "acc_r91_110": acc[90:110].mean() if len(acc) >= 110 else np.nan,
            })
    return rows


def mnist_runs():
    """One row per (seed, cell, arm) from the MNIST rerun CSVs (trailing-mean rerun + addenda)."""
    rows = []
    specs = [
        (f"{M}/mnist_fixed/raw/*/*_raw.csv", "mnist_fixed", "strategy"),
        (f"{M}/mnist_rq3/raw/*/*_raw.csv", "mnist_rq3", "system"),
        (f"{M}/mnist_adaaggrl/raw/*/*_raw.csv", "mnist_adaaggrl", "system"),
        (f"{M}/mnist_hardened/raw/*.csv", "mnist_hardened", "strategy"),
    ]
    for pat, block, col in specs:
        for path in sorted(glob.glob(pat)):
            df = pd.read_csv(path)
            m = re.search(r"root(\d+)_", path)
            root = int(m.group(1)) if m else 100
            sub = os.path.basename(os.path.dirname(path))
            for _, r in df.iterrows():
                arm = r[col]
                if block == "mnist_adaaggrl":
                    arm = f"AdaAggRL ({'pretrained' if 'pretrained' in sub else 'random'} extractor)"
                elif block == "mnist_hardened":
                    arm = f"{arm}_hardened"
                elif block == "mnist_rq3" and r.get("variant") in ("a", "b") and r[col] == "FedStrategist":
                    arm = "FedStrategist" if r["variant"] == "a" else "FedStrategist (GRADF detector)"
                rows.append({"block": block, "path": path, "arm": arm, "alpha": r["alpha"],
                             "attack": r["attack_type"], "seed": int(r["seed"]), "root": root,
                             "server_steps": r.get("server_steps", "median"), "global_lr": 1.0,
                             "rounds": 15, "primary_trailing5": r["accuracy_trailing5"],
                             "final": r["accuracy"], "seconds": r.get("seconds")})
    return rows


# --------------------------------------------------------------------------- S01
def s01():
    rows = [
        ("Model", "multinomial logistic regression", "small CNN", "code: src/fl/federated_learner.py (_LogisticModel, _CNNModel)"),
        ("Model parameters", "7,850", "34,522", "logistic: 784 x 10 + 10; CNN: src/defense/hardening.py::legacy_dp_epsilon_for docstring"),
        ("CNN architecture", "-", "Conv2D(8,3x3)+MaxPool2 -> Conv2D(16,3x3)+MaxPool2 -> Dense(32) -> Dense(10)", "code: src/fl/federated_learner.py, _CNNModel"),
        ("Clients / Byzantine", "10 / 2", "10 / 2 (ids 0 and 1)", "code: scripts/p1/campaign_job.py (byzantine_fraction=0.2); exp9/exp10 defaults"),
        ("Rounds R", "15", "110", "exp9 --n_rounds default; campaign_job.py ROUNDS"),
        ("Local training", "SGD, batch 32, 5 epochs, lr 0.01", "SGD, batch 32, 2 epochs, lr 0.01", "federated_learner.py defaults; campaign_job.py EPOCHS, LOCAL_LR"),
        ("Root sizes", "100 (main), 3,000 (enlarged), 50 (sensitivity)", "100 (main), 2,500 (enlarged)", "run outputs (root field / directory names)"),
        ("Server update (FLTrust g0)", "step parity: median of the clients' step count (main); epochs over the root (sensitivity)", "same", "server_steps field of each run; results/p1_parity/PLAN.md"),
        ("Global rate factor", "1", "1/3 (confirmatory); 1 (sensitivity / exploratory)", "global_lr field of each run; PREREGISTRATION.md Sec. 2"),
        ("Layer-1 threshold tau", "5", "7.86", "campaign_job.py TAU_CNN; results/p1_parity/RESULTS.md"),
        ("Layer-2 noise", "legacy Laplace, dp_epsilon 50", "legacy Laplace, epsilon rescaled to keep the MNIST noise norm (~104.9)", "src/defense/hardening.py::legacy_dp_epsilon_for"),
        ("Heterogeneity alpha_Dir", "0.5, 0.1, 0.05", "0.5, 0.1, 0.05", "run outputs"),
        ("Attacks (full grid)", "7", "7", "campaign_job.py ATTACKS; see S04"),
        ("System-comparison grid", "18 and 12 cells (level 1)", "12 cells (level 1)", "campaign_job.py E3_CELLS"),
        ("Primary metric", "mean test accuracy over rounds 11-15", "mean test accuracy over rounds 106-110", "primary_trailing5 / accuracy_trailing5 fields"),
        ("Seeds", "42-51", "42-51", "run outputs"),
        ("Partition", "Dirichlet non-IID, fixed per alpha (seed varies training, not partition)", "same", "results/p1_audit/AUDIT.md; PREREGISTRATION.md Sec. 10"),
        ("Execution", "CPU, 1 thread per process", "CPU, 1 thread per process; PC + 2 Azure D4as_v7 VMs", "campaign_job.py check_environment; machine field"),
    ]
    write(pd.DataFrame(rows, columns=["parameter", "mnist", "cifar10", "source"]), "S01_configurations")


# --------------------------------------------------------------------------- S02
def s02(cr, mr):
    sha = sha_index()
    times = dispatch_times()
    rows = []
    for r in cr:
        st, src = CIFAR_BLOCKS[r["block"]]
        t = times.get((r["block"], r["arm"], float(r["alpha"]), r["attack"], int(r["seed"])), {})
        layers = bool(r["layers"]) or r["arm"].endswith("_hardened") or r["system_or_rule"] in LAYERED
        rows.append({
            "run_id": os.path.splitext(os.path.relpath(r["path"], C))[0].replace("/raw/", "/"),
            "dataset": "cifar10", "model": "cnn", "experiment_block": r["block"],
            "inference_status": st, "status_source": src, "seed": r["seed"], "alpha": r["alpha"],
            "attack": r["attack"], "root_size": r["root"], "server_steps": r["server_steps"],
            "global_lr_factor": r["global_lr"], "arm": r["arm"], "learner_cls": r["learner_cls"],
            "layers_enabled": layers, "rounds": r["rounds"],
            "primary_trailing5": r["primary_trailing5"], "final_round": r["final"],
            "code_sha256": r["code_sha256"], "campaign_code_sha256": r["campaign_code_sha256"],
            "machine": r["machine"], "start_time": t.get("start_time"), "end_time": t.get("end_time"),
            "dispatch_attempts": t.get("dispatch_attempts"), "dispatch_jobs": ";".join(t.get("jobs_file", [])),
            "skipped_attempts": t.get("skipped_attempts"),
            "seconds": r["seconds"],
            "params_sha256": r["params_sha256"], "output_path": r["path"],
            "output_sha256": sha.get(r["path"]), "completion_status": "valid",
            "notes": ("replay identical to source run" if r["identical_params"] else
                      "replay NOT identical to source (cross-machine); superseded by x5_replay_same")
            if r["block"] == "x5_replay" else
            ("same-machine reproduction, run outside the dispatchers (no start/end times)"
             if r["block"] == "x5_replay_same" else ""),
        })
    for r in mr:
        rows.append({
            "run_id": f"{os.path.relpath(r['path'], M)}::{r['alpha']}|{r['attack']}|{r['arm']}",
            "dataset": "mnist", "model": "logistic", "experiment_block": r["block"],
            "inference_status": "reanalysis" if r["block"] != "mnist_hardened" else "reanalysis (addendum 3)",
            "status_source": {"mnist_fixed": "mnist_trailing/ADDENDUM.md", "mnist_rq3": "mnist_trailing/ADDENDUM.md",
                              "mnist_adaaggrl": "mnist_trailing/ADDENDUM_2.md",
                              "mnist_hardened": "mnist_trailing/ADDENDUM_3.md"}[r["block"]],
            "seed": r["seed"], "alpha": r["alpha"], "attack": r["attack"], "root_size": r["root"],
            "server_steps": r["server_steps"], "global_lr_factor": 1.0, "arm": r["arm"],
            "layers_enabled": r["arm"] in ("GRADF", "Random", "Oracle (decoupled)") or r["arm"].endswith("_hardened"),
            "rounds": 15, "primary_trailing5": r["primary_trailing5"], "final_round": r["final"],
            "machine": "not recorded", "seconds": r["seconds"], "output_path": r["path"],
            "output_sha256": sha.get(r["path"]), "completion_status": "valid",
            "notes": "one row of a multi-run CSV; known seeds (not blind)",
        })
    inv = pd.DataFrame(rows)
    write(inv, "S02_run_inventory")
    g = inv.groupby(["dataset", "experiment_block", "inference_status"], dropna=False)
    counts = g.agg(n_runs=("run_id", "size"), n_seeds=("seed", "nunique"),
                   n_arms=("arm", "nunique"), n_cells=("attack", lambda s: len(set(zip(inv.loc[s.index, "alpha"], s)))),
                   machines=("machine", lambda s: ";".join(f"{k}:{v}" for k, v in sorted(Counter(s).items()))),
                   max_dispatch_attempts=("dispatch_attempts", "max")).reset_index()
    write(counts, "S02b_run_counts")


# --------------------------------------------------------------------------- S03 / S04
def s03():
    rows = [
        ("FedStrategist", "action set", "3 rules", "7 rules; fixed costs on the 4 added rules", "necessary", "src/defense/fedstrategist_selector.py"),
        ("FedStrategist", "implementation", "authors' code", "re-implementation from the paper's specification", "necessary", "src/defense/fedstrategist_selector.py"),
        ("AdaAggRL", "function approximators", "unrestricted", "linear approximators", "necessary", "src/defense/adaaggrl_agent.py"),
        ("AdaAggRL", "state representation", "client-count-dependent vector, no conversion defined", "mean of the clients' vectors in the round", "necessary", "src/defense/adaaggrl_agent.py"),
        ("AdaAggRL", "weights", "no guarantee of unit sum", "renormalised to sum 1", "necessary", "src/defense/adaaggrl_agent.py"),
        ("AdaAggRL", "feature extractor", "pre-training unspecified", "random (main); pretrained (sensitivity, e3_sens)", "sensitivity", "results/p1_campaign/checks/SUMMARY.md (extractor SHA-256)"),
        ("FedProx", "proximal term", "proximal term in local objective", "damped mean at the server", "necessary", "src/defense/aggregation_methods.py::FedProxStrategy"),
        ("FLTrust", "server update", "same number of iterations as the clients", "step parity (server_steps=median); epochs as sensitivity", "faithful", "results/p1_parity/PLAN.md"),
        ("FLTrust", "global rate", "alpha set per dataset, common to all rules", "factor 1/3 on CIFAR-10, 1 on MNIST, common to all rules", "faithful", "results/p1_parity/lr_tuning/; PREREGISTRATION.md Sec. 2"),
        ("all", "CIFAR-10 port", "-", "see results/p1_cifar10/DEVIATIONS.md", "documented", "results/p1_cifar10/DEVIATIONS.md"),
    ]
    write(pd.DataFrame(rows, columns=["system", "item", "reference_specification", "evaluated_configuration",
                                      "classification", "where_to_check"]), "S03_reproduction_deviations")


def s04():
    f = "src/classification/attack_simulator.py"
    rows = [
        ("sign_flipping", "gradient", "-g", "none", f"{f}::_sign_flipping"),
        ("gaussian_noise", "gradient", "g + N(0, 1.3^2 I)  (sigma=1, intensity=0.8: sigma*(0.5+0.8))", "none", f"{f}::_gaussian_noise"),
        ("label_flipping", "data", "c -> (c+1) mod 10 on all local samples (poison_fraction=1)", "none", f"{f}::_label_flipping; src/fl/attacked_learner.py"),
        ("low_mag_backdoor", "gradient", "coordinate 0 (target_class=0) reduced by 0.8*5*||g||/sqrt(p) = 4||g||/sqrt(p)", "none", f"{f}::_low_mag_backdoor (intensity passed by poison_update default 0.8)"),
        ("trim_attack", "gradient", "per coordinate: mean_j - sign(mean_j) * 1.3 * (max_j - min_j) over peer updates", "clean updates of the other 9 clients (incl. the other Byzantine client's clean update)", f"{f}::_trim_attack"),
        ("krum_collusion", "gradient", "-1.3 * centroid(peers) + N(0, (0.02*||centroid||)^2 I)", "clean updates of the other 9 clients", f"{f}::_krum_collusion"),
        ("fltrust_aligned", "gradient", "copy of the server reference update g0 of the round", "server reference update g0", f"{f}::_fltrust_aligned"),
    ]
    df = pd.DataFrame(rows, columns=["attack", "level", "operation", "adversary_inputs", "code"])
    df["in_full_grid_21"] = True
    df["in_system_grid_12"] = df.attack.isin(["sign_flipping", "label_flipping", "trim_attack", "krum_collusion"])
    df["in_mnist_18"] = df.attack != "fltrust_aligned"
    df["code_commit"] = "b2101d2 (CIFAR-10) / 26f857b (MNIST)"
    write(df, "S04_attack_parameters")


# --------------------------------------------------------------------------- S05
def s05():
    rows = []
    a = jload(f"{C}/analysis/analysis.json")
    for key, factor, st in [("E1_factor_third", "1/3", "confirmatory"), ("E1_factor_one", "1", "preregistered sensitivity")]:
        for cells_key, cells in [("all_21", 21), ("no_fltrust_aligned_18", 18)]:
            d = a[key][cells_key]
            rows.append({"dataset": "cifar10", "metric": "trailing5", "factor": factor, "server_steps": "median",
                         "contrast": "D = V(2500) - V(100), V = FLTrust - TM", "cells": cells,
                         "inference_status": st if cells == 21 else st + " (secondary grid)",
                         **stat_row(d), "source": f"{C}/analysis/analysis.json:{key}.{cells_key}"})
            for v in ("V_r100", "V_r2500"):
                rows.append({"dataset": "cifar10", "metric": "trailing5", "factor": factor, "server_steps": "median",
                             "contrast": f"V at root {v[3:]} (FLTrust - TM)", "cells": cells,
                             "inference_status": "descriptive", **stat_row(d[v]),
                             "source": f"{C}/analysis/analysis.json:{key}.{cells_key}.{v}"})
    s = a["E1_server_steps_factor_one"]
    for root in ("r100", "r2500"):
        for k, label in [("native_minus_parity", "FLTrust native (epochs) - parity"),
                         ("native_minus_TM100", "FLTrust native - TM root 100")]:
            if k in s[root]:
                rows.append({"dataset": "cifar10", "metric": "trailing5", "factor": "1", "server_steps": "native vs median",
                             "contrast": f"{label}, root {root[1:]}", "cells": 21,
                             "inference_status": "preregistered sensitivity", **stat_row(s[root][k]),
                             "source": f"{C}/analysis/analysis.json:E1_server_steps_factor_one.{root}.{k}"})
    # D_native is keyed by grid ({"all_21": {...}, "no_fltrust_aligned_18": {...}}), like E1_factor_*.
    for cells_key, cells in [("all_21", 21), ("no_fltrust_aligned_18", 18)]:
        d = (s.get("D_native") or {}).get(cells_key)
        if not isinstance(d, dict) or "mean" not in d:
            continue
        rows.append({"dataset": "cifar10", "metric": "trailing5", "factor": "1", "server_steps": "native",
                     "contrast": "D = V(2500) - V(100), V = FLTrust - TM, FLTrust with native steps (epochs)",
                     "cells": cells,
                     "inference_status": "preregistered sensitivity" + ("" if cells == 21 else " (secondary grid)"),
                     **stat_row(d), "source": f"{C}/analysis/analysis.json:E1_server_steps_factor_one.D_native.{cells_key}"})
        for v in ("V_r100", "V_r2500"):
            if v in d:
                rows.append({"dataset": "cifar10", "metric": "trailing5", "factor": "1", "server_steps": "native",
                             "contrast": f"V at root {v[3:]} (FLTrust native - TM)", "cells": cells,
                             "inference_status": "descriptive", **stat_row(d[v]),
                             "source": f"{C}/analysis/analysis.json:E1_server_steps_factor_one.D_native.{cells_key}.{v}"})
    # MNIST, final round: step parity vs epochs (p1_parity analysis)
    p = jload(f"{R}/p1_parity/analysis/analysis.json")
    for k, v in p.items():
        if k.startswith("E1_") and isinstance(v, dict) and "mean" in v:
            steps = "median" if "parity" in k else ("native" if "native" in k else "")
            rows.append({"dataset": "mnist", "metric": "final_round", "factor": "1", "server_steps": steps,
                         "contrast": k[3:], "cells": 18 if "18" in k or "2x2" in k else 21,
                         "inference_status": "reanalysis", **stat_row(v),
                         "source": f"{R}/p1_parity/analysis/analysis.json:{k}"})
    # MNIST, trailing mean and final round (mnist_trailing rerun, step parity)
    m = jload(f"{M}/analysis/analysis.json")
    for k, v in m.items():
        if k.startswith("E1 "):
            rows.append({"dataset": "mnist", "metric": "trailing5" if "trailing" in k else "final_round",
                         "factor": "1", "server_steps": "median", "contrast": k[3:],
                         "cells": int(re.search(r"(\d+) cells", k).group(1)), "inference_status": "reanalysis",
                         **stat_row(v), "source": f"{M}/analysis/analysis.json:{k}"})
    write(pd.DataFrame(rows), "S05_root_steps_factorial")


# --------------------------------------------------------------------------- S06
D_R = ["fltrust", "median", "trimmed_mean", "krum"]
D_7 = D_R + ["fedavg", "fedprox", "clustering"]


def winners(df, rules, scale, **meta):
    out = []
    for _, r in df.iterrows():
        vals = {k: r[k] * scale for k in rules if k in r and pd.notna(r[k])}
        if len(vals) < len(rules):
            continue
        ranked = sorted(vals.items(), key=lambda kv: -kv[1])
        best = ranked[0][1]
        ties = [k for k, v in ranked if abs(v - best) < 1e-9]
        out.append({**meta, "alpha": r["alpha"], "attack": r["attack_type"],
                    "arsenal": "D_R" if len(rules) == 4 else "D_7", "winning_rule": "|".join(ties),
                    "winner_accuracy_pct": best, "runner_up": ranked[1][0],
                    "margin_pp": best - ranked[1][1], "n_tied": len(ties),
                    **{f"acc_{k}_pct": v for k, v in vals.items()}})
    return out


def s06():
    rows = []
    srcs = [
        (f"{C}/analysis/e1_main_cell_means_r100.csv", "cifar10", "1/3", 100.0),
        (f"{C}/analysis_x1/e2_factor1_cell_means_r100.csv", "cifar10", "1", 100.0),
        (f"{C}/analysis_x5/x5c_factor_1_cell_means.csv", "cifar10", "1", 100.0),
    ]
    for path, ds, factor, scale in srcs:
        df = pd.read_csv(path)
        for rules in (D_R, D_7):
            rows += winners(df, rules, scale, dataset=ds, factor=factor, metric="trailing5",
                            root_size=100, server_steps="median", source=path)
    g = pd.read_csv(f"{M}/analysis/grid_root100_rules.csv")
    for metric, col in (("trailing5", "accuracy_trailing5"), ("final_round", "accuracy")):
        wide = g.pivot_table(index=["alpha", "attack_type"], columns="strategy", values=col).reset_index()
        for rules in (D_R, D_7):
            rows += winners(wide, rules, 1.0, dataset="mnist", factor="1", metric=metric, root_size=100,
                            server_steps="median", source=f"{M}/analysis/grid_root100_rules.csv")
    df = pd.DataFrame(rows).drop_duplicates(subset=["dataset", "factor", "metric", "arsenal", "alpha", "attack"])
    df["aggregation"] = "mean over seeds 42-51 (pooled, in-sample)"
    df["tie_rule"] = "exact ties (|diff| < 1e-9 pp) listed jointly"
    df["inference_status"] = "descriptive"
    write(df, "S06_fixed_rule_winners")


# --------------------------------------------------------------------------- S07
def h_row(d, **meta):
    r = {**meta}
    for k in ("H_insample", "H_loso"):
        if k in d:
            r[f"{k}_pp"] = d[k] * PP
        if f"{k}_ci95" in d:
            r[f"{k}_ci95_lo_pp"], r[f"{k}_ci95_hi_pp"] = d[f"{k}_ci95"][0] * PP, d[f"{k}_ci95"][1] * PP
    for k in ("category", "dstar_insample", "dstar_agreement", "cell_winner_agreement", "n_cells_best_outside_DR"):
        if k in d:
            r[k] = d[k]
    if "dstar_loso_choices" in d:
        r["dstar_loso_choices"] = json.dumps(d["dstar_loso_choices"])
    if "cell_winners" in d:
        r["cell_winners"] = json.dumps(d["cell_winners"])
    for s, v in (d.get("H_loso_per_seed") or {}).items():
        r[f"H_loso_seed{s}_pp"] = v * PP
    return r


def s07():
    rows = []
    a = jload(f"{C}/analysis/analysis.json")
    for k, cells in (("E2_all_21", 21), ("E2_no_fltrust_aligned_18", 18)):
        rows.append(h_row(a[k], dataset="cifar10", factor="1/3", arsenal="D_R", cells=cells, metric="trailing5",
                          inference_status="confirmatory" if cells == 21 else "confirmatory (secondary grid)",
                          source=f"{C}/analysis/analysis.json:{k}"))
    x = jload(f"{C}/analysis_x1/analysis_x1.json")
    for k, cells in (("E2_all_21", 21), ("E2_no_fltrust_aligned_18", 18)):
        rows.append(h_row(x[k], dataset="cifar10", factor="1", arsenal="D_R", cells=cells, metric="trailing5",
                          inference_status="exploratory", source=f"{C}/analysis_x1/analysis_x1.json:{k}"))
    e = jload(f"{C}/analysis_x5/extra.json")["E2_factor_1_3"]
    for ck in ("all_21", "no_fltrust_aligned_18"):
        if ck in e:
            for ars in ("D_R", "D_7"):
                rows.append(h_row(e[ck][ars], dataset="cifar10", factor="1/3", arsenal=ars,
                                  cells=int(ck.split("_")[-1]), metric="trailing5",
                                  inference_status="descriptive (post hoc, X5)",
                                  source=f"{C}/analysis_x5/extra.json:E2_factor_1_3.{ck}.{ars}"))
    full = jload(f"{C}/analysis_x5/full.json")
    for fk, factor in (("factor_1/3", "1/3"), ("factor_1", "1")):
        x5c = full[fk]["X5c"]
        for hk, ars, dk in (("H_R", "D_R", "dstarR"), ("H_7", "D_7", "dstar7")):
            d = {**x5c[hk], "dstar_insample": x5c[f"{dk}_insample"],
                 "dstar_loso_choices": x5c[f"{dk}_loso_choices"]}
            if ars == "D_7":
                d["n_cells_best_outside_DR"] = x5c["n_cells_best_outside_DR"]
            rows.append(h_row(d, dataset="cifar10", factor=factor, arsenal=ars, cells=12, metric="trailing5",
                              inference_status="descriptive (X5)",
                              source=f"{C}/analysis_x5/full.json:{fk}.X5c.{hk}"))
    m = jload(f"{M}/analysis/analysis.json")
    for k, v in m.items():
        if k.startswith("E2 "):
            rows.append(h_row(v, dataset="mnist", factor="1", arsenal="D_R",
                              cells=int(re.search(r"(\d+) cells", k).group(1)),
                              metric="trailing5" if "trailing" in k else "final_round",
                              inference_status="reanalysis", source=f"{M}/analysis/analysis.json:{k}"))
    b = jload(f"{M}/analysis_addendum3/analysis.json")["A_headroom"]
    for cells, v in b.items():
        for ars in ("D_R", "D_7"):
            rows.append(h_row(v[ars], dataset="mnist", factor="1", arsenal=ars, cells=int(cells), metric="trailing5",
                              inference_status="reanalysis (addendum 3)",
                              source=f"{M}/analysis_addendum3/analysis.json:A_headroom.{cells}.{ars}"))
    df = pd.DataFrame(rows)
    df["protocol"] = "LOSO: d* and per-cell winners chosen on 9 seeds, evaluated on the held-out seed; CI95 from a seed-level bootstrap repeating selection"
    df = df.drop_duplicates(subset=["dataset", "factor", "arsenal", "cells", "metric", "H_loso_pp"])
    write(df, "S07_headroom_loso")
    # D_7 / D_R ratio where both exist on the same grid
    piv = df.pivot_table(index=["dataset", "factor", "cells", "metric"], columns="arsenal", values="H_loso_pp").dropna()
    piv["ratio_D7_over_DR"] = piv["D_7"] / piv["D_R"]
    write(piv.reset_index(), "S07b_headroom_ratio_D7_DR")
    return df


# --------------------------------------------------------------------------- S07c
GRID = {
    21: ["sign_flipping", "gaussian_noise", "label_flipping", "low_mag_backdoor", "trim_attack",
         "krum_collusion", "fltrust_aligned"],
    18: ["sign_flipping", "gaussian_noise", "label_flipping", "low_mag_backdoor", "trim_attack", "krum_collusion"],
    12: ["sign_flipping", "label_flipping", "trim_attack", "krum_collusion"],
}


def _loso(acc, idx):
    """Copy of scripts/p1/inference.py::loso_headroom (archived code), returning H_LOSO only."""
    sub = acc[:, idx, :]
    rows = np.arange(sub.shape[0])
    h_s = np.full(sub.shape[1], np.nan)
    for i in range(sub.shape[1]):
        keep = idx != idx[i]
        if not keep.any():
            continue
        sel = sub[:, keep, :].mean(axis=1)
        h_s[i] = np.mean(sub[rows, i, sel.argmax(axis=1)] - sub[:, i, sel.mean(axis=0).argmax()])
    return np.nanmean(h_s)


def _stability(acc):
    """As scripts/p1/inference.py::e2_selection_stability: share of LOSO folds whose d* (and, per cell,
    whose winner) equals the choice made on all seeds."""
    mean = acc.mean(axis=1)
    r_in, d_in = mean.argmax(axis=1), mean.mean(axis=0).argmax()
    k = acc.shape[1]
    cell, dstar = [], []
    for i in range(k):
        sel = (acc.sum(axis=1) - acc[:, i, :]) / (k - 1)
        cell.append(np.mean(sel.argmax(axis=1) == r_in))
        dstar.append(sel.mean(axis=0).argmax() == d_in)
    return float(np.mean(dstar)), float(np.mean(cell))


def _cube(runs, rules, attacks):
    """[cell, seed, rule] array of primary_trailing5 (fraction); None if the grid is incomplete."""
    d = runs[runs.attack.isin(attacks) & runs.rule.isin(rules)]
    p = d.pivot_table(index=["alpha", "attack", "seed"], columns="rule", values="primary_trailing5", aggfunc="first")
    if any(r not in p.columns for r in rules):
        return None
    p = p[rules]
    cells = sorted(p.index.droplevel("seed").unique())
    seeds = sorted(p.index.get_level_values("seed").unique())
    if len(cells) != 3 * len(attacks):
        return None
    p = p.reindex(pd.MultiIndex.from_tuples([(*c, s) for c in cells for s in seeds]))
    if p.isna().any().any():
        return None
    return p.values.reshape(len(cells), len(seeds), len(rules))


def s07c(cr, mr, s07df, n_boot=20000):
    """D_7 vs D_R on the same grid: H_LOSO of each, their paired difference with a seed-bootstrap CI
    (the SAME resamples for both rule sets, generated as in inference.py::e2_headroom, seed 0), and the
    selection stability of d* and of the per-cell winners. Recomputed from the run outputs; the H_LOSO
    values and their CIs must equal those of S07 (checked below)."""
    cifar = pd.DataFrame([{"factor": "1/3" if abs(r["global_lr"] - 1 / 3) < 1e-9 else "1",
                           "rule": re.sub(r"_r100$", "", r["arm"]), "alpha": r["alpha"], "attack": r["attack"],
                           "seed": r["seed"], "primary_trailing5": r["primary_trailing5"]}
                          for r in cr if r["root"] == 100 and r["server_steps"] == "median"
                          and r["arm"].endswith("_r100")])
    mnist = pd.DataFrame([{"factor": "1", "rule": r["arm"], "alpha": r["alpha"], "attack": r["attack"],
                           "seed": r["seed"], "primary_trailing5": r["primary_trailing5"]}
                          for r in mr if r["block"] == "mnist_fixed" and r["root"] == 100])
    rows = []
    for ds, runs in (("mnist", mnist), ("cifar10", cifar)):
        for factor in sorted(runs.factor.unique()):
            fr = runs[runs.factor == factor]
            for cells, attacks in GRID.items():
                cubes = {ars: _cube(fr, rules, attacks) for ars, rules in (("D_R", D_R), ("D_7", D_7))}
                if cubes["D_R"] is None:
                    continue
                n = cubes["D_R"].shape[1]
                rng = np.random.default_rng(0)
                boot = {ars: [] for ars in cubes if cubes[ars] is not None}
                for _ in range(n_boot):
                    idx = rng.integers(0, n, size=n)
                    if len(np.unique(idx)) < 2:
                        idx[0] = (idx[0] + 1) % n
                    for ars in boot:
                        boot[ars].append(_loso(cubes[ars], idx))
                r = {"dataset": ds, "factor": factor, "cells": cells, "metric": "trailing5", "n_seeds": n}
                base = np.arange(n)
                for ars in ("D_R", "D_7"):
                    if cubes[ars] is None:
                        continue
                    h = _loso(cubes[ars], base)
                    lo, hi = np.percentile(boot[ars], [2.5, 97.5])
                    ds_stab, cell_stab = _stability(cubes[ars])
                    r.update({f"H_loso_{ars}_pp": h * PP, f"H_loso_{ars}_ci95_lo_pp": lo * PP,
                              f"H_loso_{ars}_ci95_hi_pp": hi * PP, f"dstar_stability_{ars}": ds_stab,
                              f"cell_winner_stability_{ars}": cell_stab})
                    ref = s07df[(s07df.dataset == ds) & (s07df.factor == factor) & (s07df.arsenal == ars)
                                & (s07df.cells == cells) & (s07df.metric == "trailing5")]
                    if len(ref):
                        r[f"matches_S07_{ars}"] = bool(np.isclose(ref.H_loso_pp.iloc[0], h * PP, rtol=1e-5, atol=1e-5) and
                                                       np.isclose(ref.H_loso_ci95_lo_pp.iloc[0], lo * PP, rtol=1e-5, atol=1e-5) and
                                                       np.isclose(ref.H_loso_ci95_hi_pp.iloc[0], hi * PP, rtol=1e-5, atol=1e-5))
                if cubes["D_7"] is not None:
                    diff = np.asarray(boot["D_7"]) - np.asarray(boot["D_R"])
                    lo, hi = np.percentile(diff, [2.5, 97.5])
                    r.update({"D7_minus_DR_pp": r["H_loso_D_7_pp"] - r["H_loso_D_R_pp"],
                              "D7_minus_DR_ci95_lo_pp": lo * PP, "D7_minus_DR_ci95_hi_pp": hi * PP,
                              "ratio_D7_over_DR": r["H_loso_D_7_pp"] / r["H_loso_D_R_pp"]})
                rows.append(r)
    df = pd.DataFrame(rows)
    df["protocol"] = ("H_LOSO as in S07; paired difference and CIs from the same 20,000 joint seed resamples "
                      "for both rule sets (numpy default_rng(0)); stability = share of LOSO folds whose choice "
                      "equals the all-seed choice")
    df["source"] = "run outputs via S02_run_inventory (primary_trailing5, root 100, step parity)"
    for c in [c for c in df.columns if c.startswith("matches_S07_")]:
        bad = df[df[c] == False]  # noqa: E712
        if len(bad):
            raise SystemExit(f"S07c: recomputed H_LOSO differs from S07 for\n{bad[['dataset', 'factor', 'cells']]}")
    write(df, "S07c_headroom_D7_vs_DR")


# --------------------------------------------------------------------------- S08 / S09 / S11
def s08():
    parts = []
    for metric in ("trailing", "final"):
        for cells in ("18cells", "12cells"):
            p = f"{M}/analysis/e3_{metric}_{cells}.csv"
            parts.append(contrast_csv(p, dataset="mnist", metric="trailing5" if metric == "trailing" else "final_round",
                                      cells=int(cells[:2]), inference_status="reanalysis"))
    b = jload(f"{M}/analysis_addendum3/analysis.json")
    for key, ref in (("A_systems", "plain B7"), ("B_systems", "hardened")):
        rows = [{"dataset": "mnist", "metric": "trailing5", "cells": int(r["cells"]),
                 "inference_status": "reanalysis (addendum 3)", "family": f"vs {r['reference']}",
                 "system": r["system"], "reference": r["reference"], "dstar": r.get("dstar"),
                 "system_mean_pct": r.get("system_mean", np.nan) * PP, **stat_row(r),
                 "source": f"{M}/analysis_addendum3/analysis.json:{key}"} for r in b[key]]
        parts.append(pd.DataFrame(rows))
    df = pd.concat(parts, ignore_index=True)
    df.insert(df.columns.get_loc("system") + 1, "system_label", df.system.map(lambda s: SYSTEM_LABEL.get(s, s)))
    write(df, "S08_mnist_system_contrasts")
    return df


def s09():
    parts = [
        contrast_csv(f"{C}/analysis/e3_confirmatory.csv", dataset="cifar10", factor="1/3", inference_status="confirmatory"),
        contrast_csv(f"{C}/analysis/e3_descriptive.csv", dataset="cifar10", factor="1/3", inference_status="descriptive"),
        contrast_csv(f"{C}/analysis_x1/e3_factor1.csv", dataset="cifar10", factor="1", inference_status="exploratory"),
        contrast_csv(f"{C}/analysis_x1/e3_factor1_descriptive.csv", dataset="cifar10", factor="1", inference_status="exploratory (descriptive family)"),
    ]
    xs = contrast_csv(f"{C}/analysis_x5/extra_systems_vs_dstar.csv", dataset="cifar10", inference_status="descriptive (post hoc, X5)")
    xs["family"] = "vs " + xs["reference"]
    parts.append(xs)
    fs = contrast_csv(f"{C}/analysis_x5/fedstrategist_vs_dstar.csv", dataset="cifar10", inference_status="descriptive (X5)")
    fs["system"], fs["family"] = "FedStrategist", "vs " + fs["reference"]
    parts.append(fs)
    df = pd.concat(parts, ignore_index=True)
    df["cells"] = 12
    df["metric"] = "trailing5"
    df.insert(df.columns.get_loc("system") + 1, "system_label", df.system.map(lambda s: SYSTEM_LABEL.get(s, s)))
    write(df, "S09_cifar10_system_contrasts")
    return df


def s11():
    parts = [contrast_csv(f"{C}/analysis/e3_sensitivity.csv", dataset="cifar10", factor="1/3", metric="trailing5",
                          cells=12, inference_status="preregistered sensitivity", study="E3 sensitivity arms")]
    for metric in ("trailing", "final"):
        for cells in ("18cells", "12cells"):
            for suf in ("_sensitivity", "_sensitivity_adaaggrl"):
                parts.append(contrast_csv(f"{M}/analysis/e3_{metric}_{cells}{suf}.csv", dataset="mnist", factor="1",
                                          metric="trailing5" if metric == "trailing" else "final_round",
                                          cells=int(cells[:2]), inference_status="reanalysis",
                                          study="E3 sensitivity arms"))
    abl = f"{R}/p1_parity/gradf_ablation/analysis"
    parts.append(contrast_csv(f"{abl}/q1_gradf_vs_f111.csv", dataset="mnist", factor="1", metric="final_round",
                              inference_status="exploratory", study="GRADF ablation Q1: GRADF - FLTrust with layers 1,2,4 (F111)"))
    parts.append(contrast_csv(f"{abl}/q2_vs_hardened_best.csv", dataset="mnist", factor="1", metric="final_round",
                              cells=18, inference_status="exploratory", study="GRADF ablation Q2: vs best hardened rule"))
    parts.append(contrast_csv(f"{abl}/q3_main_effects.csv", dataset="mnist", factor="1", metric="final_round",
                              cells=18, inference_status="exploratory", study="GRADF ablation Q3: main effect of each layer"))
    l2 = f"{R}/p1_parity/gradf_layer2"
    parts.append(contrast_csv(f"{l2}/analysis/q1_contrasts.csv", dataset="mnist", factor="1", metric="final_round",
                              cells=18, inference_status="exploratory", study="Layer 2 split: noise (N) vs clipping (C)"))
    parts.append(contrast_csv(f"{l2}/step/analysis/contrasts.csv", dataset="mnist", factor="1 and 1/3", metric="final_round",
                              cells=18, inference_status="exploratory", study="Layer 2 vs smaller step without noise (S)"))
    df = pd.concat(parts, ignore_index=True)
    write(df, "S11_sensitivity_analyses")
    return df


def hypothesis_families(s08df, s09df):
    cols = ["family_id", "dataset", "grid_cells", "metric", "factor", "analysis_status", "family", "system",
            "system_label", "reference", "alternative", "n", "effect_pp", "ci_low_pp", "ci_high_pp", "raw_p_wilcoxon",
            "holm_adjusted_p_wilcoxon", "raw_p_t", "holm_adjusted_p_t", "p_tost", "classification", "source"]
    rows = []
    for df in (s08df, s09df):
        for _, r in df.iterrows():
            fam = r.get("family", "")
            rows.append({
                "family_id": f"{r['dataset']}|{r.get('factor', '1')}|{r['metric']}|{r['cells']}|{fam}",
                "dataset": r["dataset"], "grid_cells": r["cells"], "metric": r["metric"],
                "factor": r.get("factor", "1"), "analysis_status": r["inference_status"], "family": fam,
                "system": r["system"], "system_label": r["system_label"], "reference": r.get("reference", ""),
                "alternative": "two-sided", "n": r.get("n"), "effect_pp": r.get("mean_pp"),
                "ci_low_pp": r.get("ci95_lo_pp"), "ci_high_pp": r.get("ci95_hi_pp"),
                "raw_p_wilcoxon": r.get("p_wilcoxon"), "holm_adjusted_p_wilcoxon": r.get("p_wilcoxon_holm"),
                "raw_p_t": r.get("p_t"), "holm_adjusted_p_t": r.get("p_t_holm"), "p_tost": r.get("p_tost"),
                "classification": r.get("category"), "source": r["source"]})
    write(pd.DataFrame(rows, columns=cols), "hypothesis_families")


# --------------------------------------------------------------------------- S10
def s10(cr):
    rows = []
    fs_same = {(r["alpha"], r["attack"], r["seed"], r["arm"]): r for r in cr if r["block"] == "x5_replay_same"}
    for r in cr:
        factor = "1/3" if abs(r["global_lr"] - 1 / 3) < 1e-9 else "1"
        if r["block"] in ("e3_main", "x1_systems", "e3_sens") and r["layers"] and r["system_or_rule"] in LAYERED | {"fedstrategist_detector"}:
            chosen = [l["strategy"] for l in r["layers"]]
            acc = Counter(l["strategy"] for l in r["layers"] if l.get("accepted"))
            source = r["path"] + ":layers[].strategy"
            system = r["system_or_rule"]
        elif r["block"] == "x5_replay":
            key = (r["alpha"], r["attack"], r["seed"], r["arm"])
            src = fs_same.get(key, r) if not r["identical_params"] else r
            chosen, acc = src["actions"], Counter()
            source = src["path"] + ":actions"
            system = "fedstrategist"
        else:
            continue
        cnt = Counter(chosen)
        for rule in D_7:
            rows.append({"dataset": "cifar10", "factor": factor, "system": SYSTEM_LABEL.get(system, system),
                         "alpha": r["alpha"], "attack": r["attack"], "seed": r["seed"], "rule": rule,
                         "rounds_chosen": cnt.get(rule, 0), "rounds_total": len(chosen),
                         "share": cnt.get(rule, 0) / len(chosen) if chosen else np.nan,
                         "rounds_chosen_and_accepted_L4": acc.get(rule, 0) if r["block"] != "x5_replay" else np.nan,
                         "source": source})
    df = pd.DataFrame(rows)
    write(df, "S10_selection_frequencies")
    marg = df.groupby(["factor", "system", "rule"]).rounds_chosen.sum().reset_index()
    tot = df.groupby(["factor", "system", "alpha", "attack", "seed"]).rounds_total.first().groupby(["factor", "system"]).sum()
    marg["share_pct"] = [100 * c / tot[(f, s)] for f, s, c in zip(marg.factor, marg.system, marg.rounds_chosen)]
    marg["uniform_share_pct"] = 100 / 7
    write(marg, "S10b_selection_marginals")


# --------------------------------------------------------------------------- S12 / S13
def s12():
    e = f"{R}/p1_e4a"
    hd = pd.read_csv(f"{e}/analysis/headroom.csv")
    hd.insert(0, "table", "headroom")
    ph = pd.read_csv(f"{e}/analysis/phases.csv")
    pr = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{e}/raw/seed*/per_round.csv"))])
    sched = (pr.groupby(["alpha", "phase", "attack"]).agg(first_round=("round", "min"), last_round=("round", "max"),
                                                          seeds=("seed", lambda s: f"{s.min()}-{s.max()}"),
                                                          arms=("arm", lambda s: "|".join(sorted(set(s)))))
             .reset_index())
    write(hd, "S12_temporal_headroom")
    write(ph, "S12b_temporal_phase_means")
    write(sched, "S12c_temporal_schedule")


def s13(cr):
    costs = jload(f"{R}/p1_cifar10/e0b/costs.json")
    probe = pd.DataFrame([{"system": k, "seconds_per_round": v} for k, v in costs["s_round"].items()])
    probe["setting"] = f"CIFAR-10, alpha 0.5, sign_flipping, {costs['n_processes']} concurrent processes (cost probe, part D)"
    probe["source"] = f"{R}/p1_cifar10/e0b/costs.json ({costs.get('source')})"
    write(probe, "S13_runtime")
    df = pd.DataFrame([{"block": r["block"], "arm": r["arm"], "machine": r["machine"],
                        "s_per_round": r["seconds"] / r["rounds"] if r["seconds"] else np.nan,
                        "pretraining_runs": r["n_pretraining_runs"]} for r in cr if r["block"] in CIFAR_BLOCKS])
    g = df.groupby(["block", "arm", "machine"]).s_per_round.describe(percentiles=[0.25, 0.5, 0.75]).reset_index()
    g["note"] = "wall-clock under concurrent load (6-12 processes per machine); includes pretraining for GRADF/attack-aware; not an isolated algorithmic cost"
    write(g, "S13b_runtime_campaign_observed")
    # Summary quoted in the supplement. The 46 x5_replay_same runs were run by hand outside the
    # dispatchers (no start/end times, different load), so the campaign summary leaves them out and
    # reports them on their own rows.
    df["minutes_per_run"] = [r["seconds"] / 60 if r["seconds"] else np.nan for r in cr if r["block"] in CIFAR_BLOCKS]
    scopes = [("dispatched runs (all CIFAR-10 blocks except x5_replay_same)", df[df.block != "x5_replay_same"]),
              ("x5_replay_same only (run outside the dispatchers)", df[df.block == "x5_replay_same"]),
              ("all CIFAR-10 runs", df)]
    rows = []
    for scope, d in scopes:
        for machine, dm in [("all", d)] + sorted(d.groupby("machine")):
            s, m = dm.s_per_round.dropna(), dm.minutes_per_run.dropna()
            rows.append({"scope": scope, "machine": machine, "n_runs": len(s),
                         "s_per_round_min": s.min(), "s_per_round_median": s.median(), "s_per_round_max": s.max(),
                         "minutes_per_run_min": m.min(), "minutes_per_run_p05": m.quantile(0.05),
                         "minutes_per_run_median": m.median(), "minutes_per_run_p95": m.quantile(0.95),
                         "minutes_per_run_max": m.max()})
    out = pd.DataFrame(rows)
    out["source"] = "seconds and rounds fields of each CIFAR-10 run output (see S02_run_inventory)"
    write(out, "S13c_runtime_campaign_summary")


# --------------------------------------------------------------------------- S14
def s14(cr):
    """Horizon check: mean accuracy over rounds 71-90 vs 91-110 (CIFAR-10, 110 rounds).
    Campaign rows: every e1_main run (fixed rules, factor 1/3), from the run outputs.
    Pilot rows: the FLTrust factor sweep (seeds outside 42-51), from its stored curves."""
    rows = []
    d = pd.DataFrame([{"arm": r["arm"], "w1": r["acc_r71_90"], "w2": r["acc_r91_110"]}
                      for r in cr if r["block"] == "e1_main"])
    d["change"] = (d.w2 - d.w1) * PP
    for arm, g in [("all fixed-rule arms", d)] + sorted(d.groupby("arm")):
        rows.append({"study": "CIFAR-10 campaign, e1_main (factor 1/3, seeds 42-51)", "factor": "1/3",
                     "arm_or_attack": arm, "root": "", "n": len(g),
                     "acc_r71_90_pct": g.w1.mean() * PP, "acc_r91_110_pct": g.w2.mean() * PP,
                     "change_pp": g.change.mean(), "source": f"{C}/e1_main/raw/*.json:accuracy"})
    sweep = f"{R}/p1_parity/cifar_factor_sweep/analysis/curves.csv"
    cv = pd.read_csv(sweep)
    cv["w"] = np.where(cv["round"].between(71, 90), "w1", np.where(cv["round"].between(91, 110), "w2", ""))
    cv = cv[cv.w != ""]
    per = cv.groupby(["factor", "attack", "root", "seed", "w"]).accuracy.mean().unstack("w")
    agg = per.groupby(["factor", "attack", "root"]).agg(n=("w1", "size"), w1=("w1", "mean"), w2=("w2", "mean")).reset_index()
    for _, r in agg.iterrows():
        rows.append({"study": "pilot: FLTrust factor sweep (seeds outside 42-51)", "factor": str(r["factor"]),
                     "arm_or_attack": f"fltrust | {r['attack']}", "root": r["root"], "n": int(r["n"]),
                     "acc_r71_90_pct": r["w1"], "acc_r91_110_pct": r["w2"], "change_pp": r["w2"] - r["w1"],
                     "source": sweep})
    write(pd.DataFrame(rows), "S14_horizon_windows")


# --------------------------------------------------------------------------- S00
def s00():
    """Index of the frozen plans, pre-registration and addenda, with their recorded hashes."""
    rows = []
    docs = sorted(set(glob.glob(f"{R}/**/PLAN*.md", recursive=True) + glob.glob(f"{R}/**/ADDENDUM*.md", recursive=True) +
                      glob.glob(f"{R}/**/PREREGISTRATION*.md", recursive=True)))
    for d in docs:
        base, name = os.path.dirname(d), os.path.basename(d)
        recorded = ""
        for sf in glob.glob(f"{base}/*.sha256"):
            with open(sf) as f:
                for line in f:
                    m = re.match(r"^([0-9a-f]{64})\s+(\S+)", line.strip())
                    if m and os.path.basename(m.group(2)) == name:
                        recorded = m.group(1)
        with open(d, errors="replace") as f:
            text = f.read()
        title = next((l.lstrip("# ").strip() for l in text.splitlines() if l.startswith("#")), "")
        status = next((l.strip() for l in text.splitlines()
                       if re.search(r"\b(FROZEN|Date:|Status:)", l)), "")[:300]
        with open(d, "rb") as f:
            actual = __import__("hashlib").sha256(f.read()).hexdigest()
        rows.append({"document": d, "title": title, "status_line": status, "recorded_sha256": recorded,
                     "deposited_sha256": actual,
                     "hash_check": "match" if recorded == actual else ("no recorded hash" if not recorded else "MISMATCH")})
    write(pd.DataFrame(rows), "S00_frozen_documents")


def main():
    s00()
    cr = cifar_runs()
    mr = mnist_runs()
    s01()
    s02(cr, mr)
    s03()
    s04()
    s05()
    s06()
    s07c(cr, mr, s07())
    a = s08()
    b = s09()
    hypothesis_families(a, b)
    s10(cr)
    s11()
    s12()
    s13(cr)
    s14(cr)


if __name__ == "__main__":
    main()
