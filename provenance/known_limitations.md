# Known limitations of this deposit

Limitations of the study itself are discussed in the article (Threats to Validity) and in
`Supplementary_Material.pdf`. This file lists gaps in the deposit and its provenance records.

1. **Pre-registration is not externally timestamped.** Every frozen document was written before
   the runs it governs according to its file modification time, and the campaign dispatcher logs
   (all generated on the author's machine), but only 4 of the 17 documents in
   `provenance/freeze_timeline.csv` were committed before their first run, and none was pushed to
   the public repository before its first run. The CIFAR-10 pre-registration was written at
   04:02:30 on 2026-11-04 and the campaign started at 04:11:35; its first commit is at 07:59:46 the
   same day (content identical, same SHA-256) and its first push is on 2026-11-11, after the
   campaign ended. The article should describe these as *frozen plans with recorded hashes*, not
   as registrations with a third-party timestamp.
2. **One frozen code hash is not in any commit:** `scripts/p1/analyze_g0_probe.py` as hashed in
   `results/p1_cifar10/e0b/ADDENDUM4.md` (`provenance/code_hash_map.csv`, status `NOT FOUND`). It
   belongs to a CIFAR-10 pilot (E0b), not to a reported result. Four other hashes match only
   earlier commits than the archived ones (pilot and step-parity plan); the matching commits are
   listed and exist in the public repository.
3. **MNIST runs did not record the machine** or a per-run code hash; they are tied to code
   through the per-file hashes in their addenda.
4. **Package versions at run time were not recorded.** `environment/requirements-freeze-pc.txt` was
   captured after the runs. The VMs were built from the PC's freeze of 2026-11-04 (GPU packages
   replaced by CPU builds), but that file was not kept and no freeze of the VMs exists
   (`environment/hardware.md`).
5. **Per-job stderr logs are not included** (about 17 MB of TensorFlow start-up messages for the
   CIFAR-10 campaign alone). Start/end times are in the dispatcher logs.
6. **FedStrategist variant labels are inverted in early MNIST outputs.** In the code, variant `a`
   is FedStrategist's own diagnosis and variant `b` uses GRADF's detector. The early outputs
   `results/p1_parity/analysis/`, `results/p1_parity/RESULTS.md`, `results/p1_audit/` and
   `results/p1_tables/` label them the other way round. The trailing-mean rerun
   (`results/p1_parity/mnist_trailing/`) and every table in `tables/` use the code's meaning
   (`results/p1_parity/mnist_trailing/fedstrategist_check/RESULT.md`).
7. **Planning notes referenced by frozen documents are not deposited** (`docs/plano_p1_completo.md`
   and similar, internal and in Portuguese). Decisions affecting results are restated in the
   frozen documents.
8. **Datasets are not redistributed.** `data/download_datasets.py` (inside the code archives)
   downloads MNIST and CIFAR-10 and builds the partitions; the SHA-256 of the CIFAR-10 partition
   files was checked to be identical on all three machines
   (`results/p1_campaign/checks/SUMMARY.md`); the list of hashes, computed on the author's PC,
   is in `provenance/data_partitions.csv`.
