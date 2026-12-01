# Hardware and execution environment

| machine label (in run outputs) | hardware | OS | used for |
|---|---|---|---|
| `notebook-Dell-G15-5530` | Intel Core i7-13650HX (20 logical CPUs, no AVX-512), 32 GB RAM | Ubuntu 22.04.5 LTS, Linux 6.5 | CIFAR-10 campaign, X1, X5; all MNIST runs |
| `experimentos-vm2`, `experimentos-vm3` | Azure D4as_v7, AMD EPYC 9V45, 4 vCPUs, 16 GB RAM | Ubuntu 22.04.5 LTS; Linux 6.8 Azure kernel (recorded on vm2) | CIFAR-10 campaign, X1, X5 |

* CPU only, one thread per process (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `TF_NUM_INTRAOP_THREADS`, `TF_NUM_INTEROP_THREADS` = 1), `CUDA_VISIBLE_DEVICES=""`,
  `PYTHONHASHSEED=0`. On AVX-512 machines (the VMs) also `ONEDNN_MAX_CPU_ISA=AVX2` and
  `OPENBLAS_CORETYPE=Haswell`; the CIFAR-10 runner refuses to start otherwise
  (`scripts/p1/campaign_job.py::check_environment`).
* Concurrency: up to 12 processes on the PC and 4 on each VM (CIFAR-10); at most 6 processes for
  MNIST runs. Wall-clock times in the run outputs are therefore under load.
* Machine of each CIFAR-10 run: `machine` field of its JSON (`tables/S02_run_inventory.csv`).
  MNIST runs did not record the machine; their runners were launched on the PC.
* Bit-for-bit agreement between the PC and the VMs was checked before the campaign on FedAvg,
  FLTrust, Krum, Random, FedStrategist and AdaAggRL (`results/p1_campaign/checks/SUMMARY.md`).
  GRADF's DQN is not deterministic on any machine. In X5, 46 of 240 FedStrategist replays run on
  a different machine (all α = 0.5) were not identical; their 46 reproductions on the original
  machine were identical (`results/p1_campaign/X5_RESULTS.md`).

**Software.** `requirements-freeze-pc.txt` is the package list of the interpreter named in every
jobs file, captured on 2026-11-20, after the runs. Package versions at run time were not
recorded per job. The VMs' environment was built on 2026-11-04, before the campaign, from the PC's
`pip freeze` of that day: Python 3.11.6 (installed with `uv`), every package of that freeze except
the CUDA/NVIDIA packages and `torch`/`torchvision` (138 packages), and the CPU builds
`torch==2.12.0+cpu` and `torchvision==0.27.0`. The installation check on each VM printed Python
3.11.6, NumPy 2.4.6, TensorFlow 2.21.0, Keras 3.14.1 and PyTorch 2.12.0+cpu. The 2026-11-04
freeze file itself was not kept and the VMs have since been deleted, so no `pip freeze` of the VMs
exists. `requirements-freeze-pc.txt` agrees with what was recorded on 2026-11-04 (the same 138
non-GPU packages by count, and identical CUDA/NVIDIA, TensorFlow, `dp-accounting` and PyTorch
lines), but a package-by-package comparison is no longer possible.
