# Supplementary material — guide to the tables

The supplementary document of the article *Adaptive Aggregation Opportunities under Byzantine
Attacks in Federated Learning* is **`Supplementary_Material.pdf`** (supplement version 1.0). This
file only maps each table of that document to the file of this deposit that holds its values, so
that every number can be checked against the data. The CSV files in `tables/` are regenerated from
`results/` by `scripts/build_tables.py`; their identifiers (S00–S14) do not follow the numbering of
the tables in the PDF.

## Tables of the PDF

| PDF | content | values in |
|---|---|---|
| Table S1 | tabular files of the deposit | `tables/` |
| Table S2 | training examples per participant | `provenance/data_partitions.csv` |
| Table S3 | systems, controls and baselines | `S03_reproduction_deviations.csv` (deviations); archived code |
| Table S4 | attacks and adversary information | `S04_attack_parameters.csv` |
| Table S5 | runs by block and evidential status | `S02b_run_counts.csv` (per run: `S02_run_inventory.csv`) |
| Table S6 | contrasts under the final-round and last-five-rounds metrics | `S05_root_steps_factorial.csv`, `S12_temporal_headroom.csv` |
| Table S7 | out-of-sample headroom Ĥ_LOSO | `S07_headroom_loso.csv` |
| Table S8 | 𝒟₇ vs 𝒟₄ and selection stability | `S07c_headroom_D7_vs_DR.csv` (ratios also in `S07b_headroom_ratio_D7_DR.csv`) |
| Table S9 | winning rule by cell | `S06_fixed_rule_winners.csv` |
| Table S10 | temporal headroom by metric | `S12_temporal_headroom.csv` (phases: `S12b_temporal_phase_means.csv`, schedule: `S12c_temporal_schedule.csv`) |
| Table S11 | chronology of analytical decisions | `S00_frozen_documents.csv`, `provenance/freeze_timeline.csv` |
| Table S12 | root size, server training regime and global factor | `S05_root_steps_factorial.csv` |
| Table S13 | system contrasts on MNIST | `S08_mnist_system_contrasts.csv`; Holm families in `hypothesis_families.csv` |
| Table S14 | system contrasts on CIFAR-10 | `S09_cifar10_system_contrasts.csv`; Holm families in `hypothesis_families.csv` |
| Table S15 | marginal selection frequencies | `S10b_selection_marginals.csv` (per run: `S10_selection_frequencies.csv`) |
| Table S16 | GRADF ablations on MNIST | `S11_sensitivity_analyses.csv` |
| Table S17 | audit trail | evidence files listed in Section S11 of the PDF |
| Table S18 | execution time per round (cost measurement) | `S13_runtime.csv` |
| Table S19 | notation | — |

## Values quoted in the text of the PDF

| PDF section | values | in |
|---|---|---|
| S3.1 | configuration of each environment | `S01_configurations.csv` |
| S4 | accuracy change between rounds 71–90 and 91–110 | `S14_horizon_windows.csv` |
| S9.2, S9.5 | rules selected by system, cell and seed | `S10_selection_frequencies.csv` |
| S9.3, S9.4 | sensitivity configurations | `S11_sensitivity_analyses.csv` |
| S12 | campaign runtimes | `S13b_runtime_campaign_observed.csv`, `S13c_runtime_campaign_summary.csv` |

Gaps in the deposit itself are listed in `provenance/known_limitations.md`; the history of the
deposit is in `provenance/changelog.md`.
