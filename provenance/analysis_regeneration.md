# Regeneration of the analysis outputs from this deposit

**Date:** 2026-11-20. **Interpreter:** `environment/requirements-freeze-pc.txt` (Python 3.11.6).

Each analysis script was run from a fresh extraction of its code archive, with `results/` copied
from this deposit and nothing else, and its outputs were compared byte for byte (`diff -rq`)
with the outputs deposited here.

| archive | script | outputs compared | result |
|---|---|---|---|
| `b2101d2` | `scripts/p1/analyze_campaign.py` | `results/p1_campaign/analysis/` | identical (see note 1) |
| `b2101d2` | `scripts/p1/analyze_x1.py` | `results/p1_campaign/analysis_x1/` | identical |
| `b2101d2` | `scripts/p1/analyze_x5.py --part full` | `results/p1_campaign/analysis_x5/` | identical (see note 2) |
| `b2101d2` | `scripts/p1/analyze_x5_extra.py` | `results/p1_campaign/analysis_x5/` | identical (see note 2) |
| `26f857b` | `scripts/p1/analyze_mnist_trailing.py` | `results/p1_parity/mnist_trailing/analysis/` | identical |
| `26f857b` | `scripts/p1/analyze_mnist_addendum3.py` | `results/p1_parity/mnist_trailing/analysis_addendum3/` | identical (see note 2) |
| `26f857b` | `scripts/p1/analyze_e4a.py` | `results/p1_e4a/analysis/` | identical |
| `26f857b` | `scripts/p1/audit_mnist.py` | `results/p1_audit/` | identical |
| `26f857b` | `scripts/p1/analyze_parity.py` | `results/p1_parity/analysis/`, `results/p1_tables/` | identical (incl. figures) |
| `26f857b` | `scripts/p1/analyze_gradf_repeat.py` | `results/p1_parity/gradf_repeat/` | identical |
| `26f857b` | `scripts/p1/analyze_gradf_ablation.py` | `results/p1_parity/gradf_ablation/analysis/` | identical |
| `26f857b` | `scripts/p1/analyze_gradf_layer2.py` | `results/p1_parity/gradf_layer2/analysis/` | identical |
| `26f857b` | `scripts/p1/analyze_gradf_step.py` | `results/p1_parity/gradf_layer2/step/analysis/` | identical |

Bootstrap resampling in these scripts is seeded, which is why the outputs are identical rather
than equal within tolerance.

**Note 1.** `analyze_campaign.py` globs `results/p1_campaign/*/raw/*.json`. It was run before X1
and X5 existed, and the X5 replay files have no `layers` field, so it raises `KeyError` if the
`x1_*` and `x5_*` directories are present. Move them aside while running it.

**Note 2.** These scripts were written to run once and refuse to run again while their marker
file exists (`analysis_x5/.full_done`, `.extra_done`, `.existing_done`;
`mnist_trailing/analysis_addendum3/.done`). Delete the marker in the working copy to re-run.

Not re-run here: the job runners themselves (training), which need the datasets and many CPU
hours. Determinism of the runners across machines is documented in
`results/p1_campaign/checks/SUMMARY.md` and in the X5 replays (`S02_run_inventory.csv`, notes).
