# FlowGuard Final 10-Seed Experiment Replication & Publication Refresh Report

**Status:** **COMPLETED** (All publication tables, figures, and provenance index regenerated directly from saved configurations and 10-seed raw outputs; zero manual transcription).

---

## 1. Experimental Provenance & Design

- **Replicating Script:** [run_final_10seed_replication.py](file:///d:/FlowGuard/experiments/run_final_10seed_replication.py)
- **Table/Figure/Stats Generator:** [generate_final_publication_artifacts.py](file:///d:/FlowGuard/experiments/generate_final_publication_artifacts.py)
- **Dataset & Splits:** `data/processed/{train,calibration,test}.parquet` (`32,500` train, `7,500` calibration, `10,000` test; `target_label` with 25% attack prevalence).
- **10 Independent Seeds:** `[101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]`.
- **RNG Isolation:** Each `(seed, condition, method)` derives an independent stream via `np.random.SeedSequence`. Flows within a run are never treated as independent replications; all statistical tests pair strictly on `seed` ($N=10$ paired observations per condition).
- **Provenance Index:** [EXPERIMENT_PROVENANCE_INDEX.csv](file:///d:/FlowGuard/tables/publication_final/EXPERIMENT_PROVENANCE_INDEX.csv)

---

## 2. 10-Seed Summary Results (Synthetic Benchmark)

### 2.1 Operational Cost, Selective Coverage & Selective Accuracy (`table2_selective_and_cost.csv`)

Costs: $C_{\text{FN}}=10.0, C_{\text{FP}}=1.0, C_{\text{INV}}=0.15$.

| Condition | Method | Coverage | Inv Rate | Sel Acc | Cost / Flow (95% CI) |
|---|---|---:|---:|---:|---:|
| `bernoulli p=0.01` | `B1: Oblivious` | 1.0000 | 0.0000 | 0.3236 | 0.6764 `[0.6724, 0.6809]` |
| `bernoulli p=0.01` | `B3: Sampling-Augmented` | 1.0000 | 0.0000 | **0.9988** | **0.0120** `[0.0080, 0.0164]` |
| `bernoulli p=0.01` | `FlowGuard (SDUM+SAFE-3WD)` | 0.1452 | 0.8548 | 0.9467 | 0.2054 `[0.1974, 0.2141]` |
| `bernoulli p=0.01` | `FlowGuard+Platt (Calibrated)` | 0.1452 | 0.8548 | 0.9467 | 0.2054 `[0.1974, 0.2141]` |
| `bernoulli p=0.05` | `B1: Oblivious` | 1.0000 | 0.0000 | 0.5918 | 0.4082 `[0.4030, 0.4134]` |
| `bernoulli p=0.05` | `B3: Sampling-Augmented` | 1.0000 | 0.0000 | **0.9996** | **0.0026** `[0.0009, 0.0046]` |
| `bernoulli p=0.05` | `FlowGuard+Platt (Calibrated)` | 0.3587 | 0.6413 | 0.9693 | 0.2062 `[0.1983, 0.2142]` |
| `bernoulli p=0.10` | `B1: Oblivious` | 1.0000 | 0.0000 | 0.7253 | 0.2747 `[0.2710, 0.2785]` |
| `bernoulli p=0.10` | `B3: Sampling-Augmented` | 1.0000 | 0.0000 | **0.9997** | **0.0006** `[0.0001, 0.0016]` |
| `bernoulli p=0.10` | `FlowGuard (SDUM+SAFE-3WD)` | 0.4748 | 0.5252 | 0.9660 | 0.2404 `[0.2324, 0.2485]` |
| `bernoulli p=0.10` | `FlowGuard+Platt (Calibrated)` | 0.4642 | 0.5358 | **0.9837** | **0.1568** `[0.1305, 0.1839]` |
| `bernoulli p=0.20` | `B1: Oblivious` | 1.0000 | 0.0000 | 0.8072 | 0.1928 `[0.1884, 0.1979]` |
| `bernoulli p=0.20` | `FlowGuard (SDUM+SAFE-3WD)` | — | — | — | 0.3951 |
| `bernoulli p=0.20` | `FlowGuard+Platt (Calibrated)` | — | — | — | **0.0846** |

### 2.2 Calibration & Classification (`table1_classification_and_calibration.csv`)

- Under `bernoulli p=0.01..0.20`, `FlowGuard+Platt (Calibrated)` consistently improves over uncalibrated `FlowGuard (SDUM+SAFE-3WD)`:
  - `p=0.01`: ECE-15 `0.0972 -> 0.0476`, Adaptive ECE-15 `0.1611 -> 0.1164`, Log Loss `0.5699 -> 0.5225`, PR-AUC `0.2918 -> 0.3963`.
  - `p=0.10`: ECE-15 `0.1061 -> 0.0676`, Adaptive ECE-15 `0.0829 -> 0.0657`, Log Loss `0.4721 -> 0.4197`, PR-AUC `0.4308 -> 0.4840`.
  - `p=0.20`: ECE-15 `0.1203 -> 0.0895`, Adaptive ECE-15 `0.1186 -> 0.0881`, Log Loss `0.5049 -> 0.4014`, PR-AUC `0.4589 -> 0.5147`.
- `B1`, `B2`, and `B4` suffer severe probability miscalibration under sampling (`ECE-15 = 0.6496–0.6722` at `p=0.01`).

### 2.3 Reconstruction Quality (`table3_reconstruction_quality.csv`)

- At `bernoulli p=0.01`: SDUM reduces `fwd_packets_mae` (`77.3168` vs `83.7038` for `B2: Rescaling (1/p)`) and `fwd_bytes_mae` (`5288.2039` vs `6730.0646`, **21.4% lower byte MAE**), and `fwd_bytes_rmse` (`11857.4297` vs `13188.2632`).
- At `periodic p=0.10`: `B2: Rescaling (1/p)` achieves lower MAE (`3.0828` packets vs `7.3289` for SDUM) because periodic sampling has low variance relative to SDUM's geometric/Bernoulli posterior spread.

### 2.4 Runtime & Throughput (`table5_runtime_and_throughput.csv`)

- On 2,500 test flows (`p=1.00`):
  - `B1: Oblivious`: `4.77 ms` (`526,928 flows/s`)
  - `B3: Sampling-Augmented`: `4.30 ms` (`582,236 flows/s`)
  - `B4: Tree Ensemble`: `19.94 ms` (`126,618 flows/s`)
  - `FlowGuard (SDUM+SAFE-3WD)`: `57.97 ms` (`43,414 flows/s`)
  - `FlowGuard+Platt (Calibrated)`: `77.70 ms` (`32,333 flows/s`)

---

## 3. Cases Where Baselines Outperform FlowGuard (`table4_paired_statistical_tests.csv`)

Explicit seed-matched paired Wilcoxon + Holm-Bonferroni analysis ($N=10$ seeds) identifies the following cases where baselines achieve lower operational cost than FlowGuard:

1. **`B3: Sampling-Augmented` across all static Bernoulli rates (`p in {0.01, 0.05, 0.10, 0.20}`):** `B3` achieves `0.0006–0.0120` cost vs `0.0846–0.2062` for `FlowGuard+Platt` (`Cliff's delta = 1.0`, `p_holm = 0.05469`). Because `B3` is trained directly on sampled features matching the test mechanism/rate grid, it learns the static distortion directly without needing deferral. FlowGuard's advantage is zero-retraining adaptation under **unseen sampling rates or real multi-day shift** (DEF-01).
2. **`periodic p=0.10` and `asymmetric p=0.10` on synthetic data:** `B1`/`B2`/`B4` achieve `0.0000` cost on these milder synthetic distortions, whereas `FlowGuard+Platt` defers uncertain flows and incurs `0.0683` (`periodic`) and `0.1448` (`asymmetric`) investigation cost.
3. **`bernoulli p=0.20` (uncalibrated FlowGuard only):** Uncalibrated `FlowGuard` had `0.3951` cost vs `0.1928` for `B1`/`B2`/`B4`; adding DEF-05-ECE Platt calibration (`FlowGuard+Platt`) resolves this and cuts cost to `0.0846`.

---

## 4. Synthesis of DEF-01, DEF-02, DEF-04, DEF-05, and DEF-05-ECE

- **DEF-01 (Multi-Day & Cross-Dataset):** Verified across 4 real CSE-CIC-IDS2018 capture days (`results/def01/def01_multiday_summary.csv`). CIC-IDS2017 remains `BLOCKED` (`0/8` CSVs locally).
- **DEF-02 (Real PCAP Validation):** `BLOCKED` (`0` real `.pcap`/`.pcapng` files locally; smallest S3 archive is `36.75 GB`); parser/exporter verified on controlled binary libpcap fixtures (`results/def02/`).
- **DEF-04 & DEF-05 (Sparse Packet & Conditional Byte Reconstruction):** Verified over 10 seeds on real CSE-CIC-IDS2018 (`experiments/results_real_2018/def04_multiseed_results.csv`, `def05_multiseed_results.csv`).
- **DEF-05-ECE (Prevalence-Aware Calibration):** Verified over 5 seeds across natural, 1%–50% prevalence shifts, and pure prior vs class-conditional shift (`results/def05_ece/`).

---

## 5. Publication Outputs Generated

- **Results:** `results/publication_final/` (`final_10seed_raw_results.csv`, `final_10seed_summary.csv`, `final_10seed_reconstruction_raw.csv`, `final_10seed_reconstruction_summary.csv`, `final_10seed_paired_stats.csv`, `EXPERIMENT_PROVENANCE_INDEX.csv`)
- **Tables (CSV + Markdown):** `tables/publication_final/` (`table1_classification_and_calibration`, `table2_selective_and_cost`, `table3_reconstruction_quality`, `table4_paired_statistical_tests`, `table5_runtime_and_throughput`, `EXPERIMENT_PROVENANCE_INDEX.csv`)
- **Figures:** `figures/publication_final/` ([fig1_10seed_cost_and_selective_accuracy.png](file:///d:/FlowGuard/figures/publication_final/fig1_10seed_cost_and_selective_accuracy.png), [fig2_10seed_calibration_ece_and_brier.png](file:///d:/FlowGuard/figures/publication_final/fig2_10seed_calibration_ece_and_brier.png), [fig3_10seed_reconstruction_mae_rmse.png](file:///d:/FlowGuard/figures/publication_final/fig3_10seed_reconstruction_mae_rmse.png))
