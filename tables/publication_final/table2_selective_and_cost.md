# Table 2: 10-Seed Selective Coverage, Risk & Operational Cost (C_FN=10, C_FP=1, C_INV=0.15)

**Provenance:** Source: results/publication_final/final_10seed_raw_results.csv | Dataset: data/processed/{train,calibration,test}.parquet | Seeds: [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]

| mechanism | sampling_rate | method | coverage_mean | investigation_rate_mean | selective_accuracy_mean | selective_risk_mean | operational_cost_mean | operational_cost_ci_low | operational_cost_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| asymmetric | 0.1 | B1: Oblivious | 1.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| asymmetric | 0.1 | B2: Rescaling (1/p) | 1.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| asymmetric | 0.1 | B3: Sampling-Augmented | 1.0 | 0.0 | 1.0 | 0.0 | 0.0004 | 0.0 | 0.0012 |
| asymmetric | 0.1 | B4: Tree Ensemble | 1.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | 0.3228 | 0.6772 | 0.9866 | 0.0134 | 0.1448 | 0.135 | 0.1551 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | 0.3228 | 0.6772 | 0.9866 | 0.0134 | 0.1448 | 0.135 | 0.1551 |
| bernoulli | 0.01 | B1: Oblivious | 1.0 | 0.0 | 0.3236 | 0.6764 | 0.6764 | 0.6724 | 0.6809 |
| bernoulli | 0.01 | B2: Rescaling (1/p) | 1.0 | 0.0 | 0.3236 | 0.6764 | 0.6764 | 0.6724 | 0.6809 |
| bernoulli | 0.01 | B3: Sampling-Augmented | 1.0 | 0.0 | 0.9988 | 0.0012 | 0.012 | 0.008 | 0.0164 |
| bernoulli | 0.01 | B4: Tree Ensemble | 1.0 | 0.0 | 0.3236 | 0.6764 | 0.6764 | 0.6724 | 0.6809 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | 0.1452 | 0.8548 | 0.9467 | 0.0533 | 0.2054 | 0.1974 | 0.2141 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | 0.1452 | 0.8548 | 0.9467 | 0.0533 | 0.2054 | 0.1974 | 0.2141 |
| bernoulli | 0.05 | B1: Oblivious | 1.0 | 0.0 | 0.5918 | 0.4082 | 0.4082 | 0.403 | 0.4134 |
| bernoulli | 0.05 | B2: Rescaling (1/p) | 1.0 | 0.0 | 0.5918 | 0.4082 | 0.4082 | 0.403 | 0.4134 |
| bernoulli | 0.05 | B3: Sampling-Augmented | 1.0 | 0.0 | 0.9996 | 0.0004 | 0.0026 | 0.0009 | 0.0046 |
| bernoulli | 0.05 | B4: Tree Ensemble | 1.0 | 0.0 | 0.5918 | 0.4082 | 0.4082 | 0.403 | 0.4134 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | 0.3588 | 0.6412 | 0.969 | 0.031 | 0.2074 | 0.199 | 0.2157 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | 0.3587 | 0.6413 | 0.9693 | 0.0307 | 0.2062 | 0.1983 | 0.2142 |
| bernoulli | 0.1 | B1: Oblivious | 1.0 | 0.0 | 0.7253 | 0.2747 | 0.2747 | 0.271 | 0.2785 |
| bernoulli | 0.1 | B2: Rescaling (1/p) | 1.0 | 0.0 | 0.7253 | 0.2747 | 0.2747 | 0.271 | 0.2785 |
| bernoulli | 0.1 | B3: Sampling-Augmented | 1.0 | 0.0 | 0.9997 | 0.0003 | 0.0006 | 0.0001 | 0.0016 |
| bernoulli | 0.1 | B4: Tree Ensemble | 1.0 | 0.0 | 0.7253 | 0.2747 | 0.2747 | 0.271 | 0.2785 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | 0.4748 | 0.5252 | 0.966 | 0.034 | 0.2404 | 0.2324 | 0.2485 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | 0.4642 | 0.5358 | 0.9837 | 0.0163 | 0.1568 | 0.1305 | 0.1839 |
| bernoulli | 0.2 | B1: Oblivious | 1.0 | 0.0 | 0.8072 | 0.1928 | 0.1928 | 0.1884 | 0.1979 |
| bernoulli | 0.2 | B2: Rescaling (1/p) | 1.0 | 0.0 | 0.8072 | 0.1928 | 0.1928 | 0.1884 | 0.1979 |
| bernoulli | 0.2 | B3: Sampling-Augmented | 1.0 | 0.0 | 0.9997 | 0.0003 | 0.0007 | 0.0001 | 0.0016 |
| bernoulli | 0.2 | B4: Tree Ensemble | 1.0 | 0.0 | 0.8072 | 0.1928 | 0.1928 | 0.1884 | 0.1979 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | 0.5798 | 0.4202 | 0.9426 | 0.0574 | 0.3951 | 0.3847 | 0.4087 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | 0.439 | 0.561 | 0.9998 | 0.0002 | 0.0846 | 0.0804 | 0.0876 |
| bernoulli | 1.0 | B1: Oblivious | 1.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bernoulli | 1.0 | B2: Rescaling (1/p) | 1.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bernoulli | 1.0 | B3: Sampling-Augmented | 1.0 | 0.0 | 1.0 | 0.0 | 0.0004 | 0.0 | 0.0012 |
| bernoulli | 1.0 | B4: Tree Ensemble | 1.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | 1.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | 1.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| periodic | 0.1 | B1: Oblivious | 1.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| periodic | 0.1 | B2: Rescaling (1/p) | 1.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| periodic | 0.1 | B3: Sampling-Augmented | 1.0 | 0.0 | 1.0 | 0.0 | 0.0004 | 0.0 | 0.0012 |
| periodic | 0.1 | B4: Tree Ensemble | 1.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | 0.5708 | 0.4292 | 0.9636 | 0.0364 | 0.272 | 0.2659 | 0.2777 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | 0.5445 | 0.4555 | 1.0 | 0.0 | 0.0683 | 0.0673 | 0.0693 |
