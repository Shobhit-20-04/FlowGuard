# Table 5: 10-Seed Inference Runtime (ms / 2500 flows) & Throughput (flows/s)

**Provenance:** Source: results/publication_final/final_10seed_raw_results.csv | Dataset: data/processed/{train,calibration,test}.parquet | Seeds: [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]

| sampling_rate | method | inference_time_ms_mean | throughput_flows_per_sec_mean |
| --- | --- | --- | --- |
| 0.01 | B1: Oblivious | 7.06 | 356871.81 |
| 0.01 | B2: Rescaling (1/p) | 8.54 | 297097.48 |
| 0.01 | B3: Sampling-Augmented | 4.97 | 505670.81 |
| 0.01 | B4: Tree Ensemble | 21.41 | 119104.19 |
| 0.01 | FlowGuard (SDUM+SAFE-3WD) | 311.4 | 8044.17 |
| 0.01 | FlowGuard+Platt (Calibrated) | 342.83 | 7305.87 |
| 0.05 | B1: Oblivious | 7.0 | 358389.98 |
| 0.05 | B2: Rescaling (1/p) | 8.85 | 289218.16 |
| 0.05 | B3: Sampling-Augmented | 5.15 | 488949.14 |
| 0.05 | B4: Tree Ensemble | 21.89 | 115853.63 |
| 0.05 | FlowGuard (SDUM+SAFE-3WD) | 316.35 | 7925.33 |
| 0.05 | FlowGuard+Platt (Calibrated) | 345.34 | 7257.29 |
| 0.1 | B1: Oblivious | 6.95 | 363842.69 |
| 0.1 | B2: Rescaling (1/p) | 8.58 | 293744.35 |
| 0.1 | B3: Sampling-Augmented | 4.82 | 520770.89 |
| 0.1 | B4: Tree Ensemble | 21.44 | 117697.91 |
| 0.1 | FlowGuard (SDUM+SAFE-3WD) | 317.99 | 7874.25 |
| 0.1 | FlowGuard+Platt (Calibrated) | 341.18 | 7338.92 |
| 0.2 | B1: Oblivious | 7.25 | 348931.37 |
| 0.2 | B2: Rescaling (1/p) | 8.23 | 311015.19 |
| 0.2 | B3: Sampling-Augmented | 4.53 | 553035.4 |
| 0.2 | B4: Tree Ensemble | 19.65 | 127752.11 |
| 0.2 | FlowGuard (SDUM+SAFE-3WD) | 316.6 | 7906.47 |
| 0.2 | FlowGuard+Platt (Calibrated) | 338.75 | 7389.07 |
| 1.0 | B1: Oblivious | 4.64 | 541487.15 |
| 1.0 | B2: Rescaling (1/p) | 4.75 | 526928.32 |
| 1.0 | B3: Sampling-Augmented | 4.3 | 582235.95 |
| 1.0 | B4: Tree Ensemble | 19.94 | 126617.94 |
| 1.0 | FlowGuard (SDUM+SAFE-3WD) | 57.97 | 43413.87 |
| 1.0 | FlowGuard+Platt (Calibrated) | 77.7 | 32333.09 |
