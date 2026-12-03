# Table 4: Seed-Matched Paired Wilcoxon + Holm-Bonferroni + Effect Sizes

**Provenance:** Source: results/publication_final/final_10seed_raw_results.csv | Dataset: data/processed/{train,calibration,test}.parquet | Seeds: [101, 202, 303, 404, 505, 606, 707, 808, 909, 1010]

| mechanism | sampling_rate | flowguard_variant | baseline | metric | fg_mean | baseline_mean | flowguard_outperforms | p_value_holm | significant_holm_0.05 | cliffs_delta | cohens_d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | operational_cost | 0.14477 | 0.0 | False | 0.05469 | False | 1.0 | 11.76852 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | pr_auc | 0.47189 | 1.0 | False | 0.05469 | False | -1.0 | -38.26722 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | ece_15 | 0.09608 | 0.00113 | False | 0.05469 | False | 1.0 | 20.73245 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | adaptive_ece_15 | 0.09283 | 0.00103 | False | 0.05469 | False | 1.0 | 19.48152 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | brier_score | 0.16237 | 0.0 | False | 0.05469 | False | 1.0 | 79.71324 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | selective_accuracy | 0.98655 | 1.0 | False | 0.05469 | False | -1.0 | -3.54913 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | operational_cost | 0.14477 | 0.0 | False | 0.05469 | False | 1.0 | 11.76852 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | pr_auc | 0.47189 | 1.0 | False | 0.05469 | False | -1.0 | -38.26722 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | ece_15 | 0.09608 | 0.00109 | False | 0.05469 | False | 1.0 | 20.74085 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | adaptive_ece_15 | 0.09283 | 0.00099 | False | 0.05469 | False | 1.0 | 19.49026 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | brier_score | 0.16237 | 0.0 | False | 0.05469 | False | 1.0 | 79.71351 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | selective_accuracy | 0.98655 | 1.0 | False | 0.05469 | False | -1.0 | -3.54913 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | operational_cost | 0.14477 | 0.0004 | False | 0.05469 | False | 1.0 | 11.70511 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | pr_auc | 0.47189 | 1.0 | False | 0.05469 | False | -1.0 | -38.26722 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | ece_15 | 0.09608 | 0.00018 | False | 0.05469 | False | 1.0 | 20.93943 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | adaptive_ece_15 | 0.09283 | 0.00017 | False | 0.05469 | False | 1.0 | 19.66031 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | brier_score | 0.16237 | 4e-05 | False | 0.05469 | False | 1.0 | 79.61913 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | selective_accuracy | 0.98655 | 0.99996 | False | 0.05469 | False | -1.0 | -3.53759 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | operational_cost | 0.14477 | 0.0 | False | 0.05469 | True | 1.0 | 11.76852 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | pr_auc | 0.47189 | 1.0 | False | 0.05469 | True | -1.0 | -38.26722 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | ece_15 | 0.09608 | 0.0032 | False | 0.05469 | True | 1.0 | 20.27994 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | adaptive_ece_15 | 0.09283 | 0.00288 | False | 0.05469 | True | 1.0 | 19.08389 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | brier_score | 0.16237 | 2e-05 | False | 0.05469 | True | 1.0 | 79.70426 |
| asymmetric | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | selective_accuracy | 0.98655 | 1.0 | False | 0.05469 | True | -1.0 | -3.54913 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | operational_cost | 0.14477 | 0.0 | False | 0.05469 | False | 1.0 | 11.76852 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | pr_auc | 0.58751 | 1.0 | False | 0.05469 | False | -1.0 | -17.05163 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | ece_15 | 0.07764 | 0.00113 | False | 0.05469 | False | 1.0 | 13.47928 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | adaptive_ece_15 | 0.09282 | 0.00103 | False | 0.05469 | False | 1.0 | 15.00148 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | brier_score | 0.14568 | 0.0 | False | 0.05469 | False | 1.0 | 54.84872 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | selective_accuracy | 0.98655 | 1.0 | False | 0.05469 | False | -1.0 | -3.54913 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | operational_cost | 0.14477 | 0.0 | False | 0.05469 | False | 1.0 | 11.76852 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | pr_auc | 0.58751 | 1.0 | False | 0.05469 | False | -1.0 | -17.05163 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | ece_15 | 0.07764 | 0.00109 | False | 0.05469 | False | 1.0 | 13.48587 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | adaptive_ece_15 | 0.09282 | 0.00099 | False | 0.05469 | False | 1.0 | 15.00801 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | brier_score | 0.14568 | 0.0 | False | 0.05469 | False | 1.0 | 54.84892 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | selective_accuracy | 0.98655 | 1.0 | False | 0.05469 | False | -1.0 | -3.54913 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | operational_cost | 0.14477 | 0.0004 | False | 0.05469 | False | 1.0 | 11.70511 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | pr_auc | 0.58751 | 1.0 | False | 0.05469 | False | -1.0 | -17.05163 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | ece_15 | 0.07764 | 0.00018 | False | 0.05469 | False | 1.0 | 13.64625 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | adaptive_ece_15 | 0.09282 | 0.00017 | False | 0.05469 | False | 1.0 | 15.13973 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | brier_score | 0.14568 | 4e-05 | False | 0.05469 | False | 1.0 | 54.8039 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | selective_accuracy | 0.98655 | 0.99996 | False | 0.05469 | False | -1.0 | -3.53759 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | operational_cost | 0.14477 | 0.0 | False | 0.05469 | True | 1.0 | 11.76852 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | pr_auc | 0.58751 | 1.0 | False | 0.05469 | True | -1.0 | -17.05163 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | ece_15 | 0.07764 | 0.0032 | False | 0.05469 | True | 1.0 | 13.11468 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | adaptive_ece_15 | 0.09282 | 0.00288 | False | 0.05469 | True | 1.0 | 14.69623 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | brier_score | 0.14568 | 2e-05 | False | 0.05469 | True | 1.0 | 54.84184 |
| asymmetric | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | selective_accuracy | 0.98655 | 1.0 | False | 0.05469 | True | -1.0 | -3.54913 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | operational_cost | 0.20541 | 0.67636 | True | 0.05469 | True | -1.0 | -41.60199 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | pr_auc | 0.29176 | 0.82748 | False | 0.05469 | True | -1.0 | -19.91092 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | ece_15 | 0.0972 | 0.67089 | True | 0.05469 | True | -1.0 | -87.72349 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | adaptive_ece_15 | 0.16106 | 0.67125 | True | 0.05469 | True | -1.0 | -45.91282 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | brier_score | 0.19188 | 0.66696 | True | 0.05469 | True | -1.0 | -84.59586 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | selective_accuracy | 0.94672 | 0.32364 | True | 0.05469 | True | 1.0 | 71.40575 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | operational_cost | 0.20541 | 0.67636 | True | 0.05469 | True | -1.0 | -41.60199 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | pr_auc | 0.29176 | 0.83517 | False | 0.05469 | True | -1.0 | -26.27516 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | ece_15 | 0.0972 | 0.67223 | True | 0.05469 | True | -1.0 | -87.5166 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | adaptive_ece_15 | 0.16106 | 0.67262 | True | 0.05469 | True | -1.0 | -45.94072 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | brier_score | 0.19188 | 0.66934 | True | 0.05469 | True | -1.0 | -84.19235 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | selective_accuracy | 0.94672 | 0.32364 | True | 0.05469 | True | 1.0 | 71.40575 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | operational_cost | 0.20541 | 0.012 | False | 0.05469 | True | 1.0 | 16.812 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | pr_auc | 0.29176 | 0.99997 | False | 0.05469 | True | -1.0 | -83.33734 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | ece_15 | 0.0972 | 0.00272 | False | 0.05469 | True | 1.0 | 22.15809 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | adaptive_ece_15 | 0.16106 | 0.00178 | False | 0.05469 | True | 1.0 | 16.00748 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | brier_score | 0.19188 | 0.00091 | False | 0.05469 | True | 1.0 | 69.13676 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | selective_accuracy | 0.94672 | 0.9988 | False | 0.05469 | True | -1.0 | -7.33434 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | operational_cost | 0.20541 | 0.67636 | True | 0.05469 | True | -1.0 | -41.60199 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | pr_auc | 0.29176 | 0.88515 | False | 0.05469 | True | -1.0 | -41.20132 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | ece_15 | 0.0972 | 0.64959 | True | 0.05469 | True | -1.0 | -68.29536 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | adaptive_ece_15 | 0.16106 | 0.65187 | True | 0.05469 | True | -1.0 | -40.95933 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | brier_score | 0.19188 | 0.63108 | True | 0.05469 | True | -1.0 | -47.9227 |
| bernoulli | 0.01 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | selective_accuracy | 0.94672 | 0.32364 | True | 0.05469 | True | 1.0 | 71.40575 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B1: Oblivious | operational_cost | 0.20541 | 0.67636 | True | 0.05469 | True | -1.0 | -41.60199 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B1: Oblivious | pr_auc | 0.3963 | 0.82748 | False | 0.05469 | True | -1.0 | -10.87703 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B1: Oblivious | ece_15 | 0.04759 | 0.67089 | True | 0.05469 | True | -1.0 | -67.95267 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B1: Oblivious | adaptive_ece_15 | 0.11638 | 0.67125 | True | 0.05469 | True | -1.0 | -26.40425 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B1: Oblivious | brier_score | 0.17443 | 0.66696 | True | 0.05469 | True | -1.0 | -84.57295 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B1: Oblivious | selective_accuracy | 0.94672 | 0.32364 | True | 0.05469 | True | 1.0 | 71.40575 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | operational_cost | 0.20541 | 0.67636 | True | 0.05469 | True | -1.0 | -41.60199 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | pr_auc | 0.3963 | 0.83517 | False | 0.05469 | True | -1.0 | -12.28974 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | ece_15 | 0.04759 | 0.67223 | True | 0.05469 | True | -1.0 | -67.93648 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | adaptive_ece_15 | 0.11638 | 0.67262 | True | 0.05469 | True | -1.0 | -26.45384 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | brier_score | 0.17443 | 0.66934 | True | 0.05469 | True | -1.0 | -84.21187 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | selective_accuracy | 0.94672 | 0.32364 | True | 0.05469 | True | 1.0 | 71.40575 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | operational_cost | 0.20541 | 0.012 | False | 0.05469 | True | 1.0 | 16.812 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | pr_auc | 0.3963 | 0.99997 | False | 0.05469 | True | -1.0 | -19.90528 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | ece_15 | 0.04759 | 0.00272 | False | 0.05469 | True | 1.0 | 5.81484 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | adaptive_ece_15 | 0.11638 | 0.00178 | False | 0.05469 | True | 1.0 | 5.61122 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | brier_score | 0.17443 | 0.00091 | False | 0.05469 | True | 1.0 | 54.84896 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | selective_accuracy | 0.94672 | 0.9988 | False | 0.05469 | True | -1.0 | -7.33434 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | operational_cost | 0.20541 | 0.67636 | True | 0.05469 | True | -1.0 | -41.60199 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | pr_auc | 0.3963 | 0.88515 | False | 0.05469 | True | -1.0 | -15.05093 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | ece_15 | 0.04759 | 0.64959 | True | 0.05469 | True | -1.0 | -58.25571 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | adaptive_ece_15 | 0.11638 | 0.65187 | True | 0.05469 | True | -1.0 | -24.92078 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | brier_score | 0.17443 | 0.63108 | True | 0.05469 | True | -1.0 | -49.13636 |
| bernoulli | 0.01 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | selective_accuracy | 0.94672 | 0.32364 | True | 0.05469 | True | 1.0 | 71.40575 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | operational_cost | 0.20738 | 0.40824 | True | 0.05469 | True | -1.0 | -17.36703 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | pr_auc | 0.37132 | 0.8849 | False | 0.05469 | True | -1.0 | -22.81974 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | ece_15 | 0.10564 | 0.4044 | True | 0.05469 | True | -1.0 | -36.02456 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | adaptive_ece_15 | 0.0984 | 0.40467 | True | 0.05469 | True | -1.0 | -30.76577 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | brier_score | 0.17144 | 0.40135 | True | 0.05469 | True | -1.0 | -36.89647 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | selective_accuracy | 0.96901 | 0.59176 | True | 0.05469 | True | 1.0 | 54.97024 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | operational_cost | 0.20738 | 0.40824 | True | 0.05469 | True | -1.0 | -17.36703 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | pr_auc | 0.37132 | 0.89743 | False | 0.05469 | True | -1.0 | -28.63052 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | ece_15 | 0.10564 | 0.40612 | True | 0.05469 | True | -1.0 | -34.94744 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | adaptive_ece_15 | 0.0984 | 0.40658 | True | 0.05469 | True | -1.0 | -30.29592 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | brier_score | 0.17144 | 0.40397 | True | 0.05469 | True | -1.0 | -34.06069 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | selective_accuracy | 0.96901 | 0.59176 | True | 0.05469 | True | 1.0 | 54.97024 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | operational_cost | 0.20738 | 0.00256 | False | 0.05469 | True | 1.0 | 20.56043 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | pr_auc | 0.37132 | 0.99998 | False | 0.05469 | True | -1.0 | -44.48038 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | ece_15 | 0.10564 | 0.00156 | False | 0.05469 | True | 1.0 | 17.7911 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | adaptive_ece_15 | 0.0984 | 0.00065 | False | 0.05469 | True | 1.0 | 12.19152 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | brier_score | 0.17144 | 0.00036 | False | 0.05469 | True | 1.0 | 57.92095 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | selective_accuracy | 0.96901 | 0.9996 | False | 0.05469 | True | -1.0 | -11.42761 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | operational_cost | 0.20738 | 0.40824 | True | 0.05469 | True | -1.0 | -17.36703 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | pr_auc | 0.37132 | 0.93741 | False | 0.05469 | True | -1.0 | -30.17276 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | ece_15 | 0.10564 | 0.38904 | True | 0.05469 | True | -1.0 | -29.16007 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | adaptive_ece_15 | 0.0984 | 0.39037 | True | 0.05469 | True | -1.0 | -26.22418 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | brier_score | 0.17144 | 0.37527 | True | 0.05469 | True | -1.0 | -21.82981 |
| bernoulli | 0.05 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | selective_accuracy | 0.96901 | 0.59176 | True | 0.05469 | True | 1.0 | 54.97024 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B1: Oblivious | operational_cost | 0.2062 | 0.40824 | True | 0.05469 | True | -1.0 | -17.90842 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B1: Oblivious | pr_auc | 0.42152 | 0.8849 | False | 0.05469 | True | -1.0 | -16.7421 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B1: Oblivious | ece_15 | 0.05008 | 0.4044 | True | 0.05469 | True | -1.0 | -30.86875 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B1: Oblivious | adaptive_ece_15 | 0.07663 | 0.40467 | True | 0.05469 | True | -1.0 | -31.33494 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B1: Oblivious | brier_score | 0.15826 | 0.40135 | True | 0.05469 | True | -1.0 | -38.82464 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B1: Oblivious | selective_accuracy | 0.96934 | 0.59176 | True | 0.05469 | True | 1.0 | 55.31256 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | operational_cost | 0.2062 | 0.40824 | True | 0.05469 | True | -1.0 | -17.90842 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | pr_auc | 0.42152 | 0.89743 | False | 0.05469 | True | -1.0 | -19.47444 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | ece_15 | 0.05008 | 0.40612 | True | 0.05469 | True | -1.0 | -30.42977 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | adaptive_ece_15 | 0.07663 | 0.40658 | True | 0.05469 | True | -1.0 | -30.90635 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | brier_score | 0.15826 | 0.40397 | True | 0.05469 | True | -1.0 | -35.84745 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | selective_accuracy | 0.96934 | 0.59176 | True | 0.05469 | True | 1.0 | 55.31256 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | operational_cost | 0.2062 | 0.00256 | False | 0.05469 | True | 1.0 | 21.1438 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | pr_auc | 0.42152 | 0.99998 | False | 0.05469 | True | -1.0 | -26.99201 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | ece_15 | 0.05008 | 0.00156 | False | 0.05469 | True | 1.0 | 4.92157 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | adaptive_ece_15 | 0.07663 | 0.00065 | False | 0.05469 | True | 1.0 | 8.78596 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | brier_score | 0.15826 | 0.00036 | False | 0.05469 | True | 1.0 | 52.34397 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | selective_accuracy | 0.96934 | 0.9996 | False | 0.05469 | True | -1.0 | -11.72332 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | operational_cost | 0.2062 | 0.40824 | True | 0.05469 | True | -1.0 | -17.90842 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | pr_auc | 0.42152 | 0.93741 | False | 0.05469 | True | -1.0 | -20.8616 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | ece_15 | 0.05008 | 0.38904 | True | 0.05469 | True | -1.0 | -27.01519 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | adaptive_ece_15 | 0.07663 | 0.39037 | True | 0.05469 | True | -1.0 | -27.05726 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | brier_score | 0.15826 | 0.37527 | True | 0.05469 | True | -1.0 | -23.19165 |
| bernoulli | 0.05 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | selective_accuracy | 0.96934 | 0.59176 | True | 0.05469 | True | 1.0 | 55.31256 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | operational_cost | 0.24038 | 0.27468 | True | 0.05469 | True | -1.0 | -3.18542 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | pr_auc | 0.43082 | 0.92189 | False | 0.05469 | True | -1.0 | -26.62764 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | ece_15 | 0.10607 | 0.27195 | True | 0.05469 | True | -1.0 | -28.71855 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | adaptive_ece_15 | 0.08293 | 0.27228 | True | 0.05469 | True | -1.0 | -22.7033 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | brier_score | 0.15792 | 0.2698 | True | 0.05469 | True | -1.0 | -22.51895 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | selective_accuracy | 0.96596 | 0.72532 | True | 0.05469 | True | 1.0 | 49.38208 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | operational_cost | 0.24038 | 0.27468 | True | 0.05469 | True | -1.0 | -3.18542 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | pr_auc | 0.43082 | 0.92459 | False | 0.05469 | True | -1.0 | -27.99354 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | ece_15 | 0.10607 | 0.27339 | True | 0.05469 | True | -1.0 | -28.82719 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | adaptive_ece_15 | 0.08293 | 0.27373 | True | 0.05469 | True | -1.0 | -22.79423 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | brier_score | 0.15792 | 0.2718 | True | 0.05469 | True | -1.0 | -22.75916 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | selective_accuracy | 0.96596 | 0.72532 | True | 0.05469 | True | 1.0 | 49.38208 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | operational_cost | 0.24038 | 0.00064 | False | 0.05469 | True | 1.0 | 24.29108 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | pr_auc | 0.43082 | 0.99999 | False | 0.05469 | True | -1.0 | -40.86755 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | ece_15 | 0.10607 | 0.00122 | False | 0.05469 | True | 1.0 | 27.94124 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | adaptive_ece_15 | 0.08293 | 0.00051 | False | 0.05469 | True | 1.0 | 11.64268 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | brier_score | 0.15792 | 0.00036 | False | 0.05469 | True | 1.0 | 66.69915 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | selective_accuracy | 0.96596 | 0.99972 | False | 0.05469 | True | -1.0 | -16.1884 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | operational_cost | 0.24038 | 0.27468 | True | 0.05469 | True | -1.0 | -3.18542 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | pr_auc | 0.43082 | 0.95659 | False | 0.05469 | True | -1.0 | -26.49672 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | ece_15 | 0.10607 | 0.26089 | True | 0.05469 | True | -1.0 | -29.35997 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | adaptive_ece_15 | 0.08293 | 0.26225 | True | 0.05469 | True | -1.0 | -22.49308 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | brier_score | 0.15792 | 0.25121 | True | 0.05469 | True | -1.0 | -21.26698 |
| bernoulli | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | selective_accuracy | 0.96596 | 0.72532 | True | 0.05469 | True | 1.0 | 49.38208 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | operational_cost | 0.15678 | 0.27468 | True | 0.05469 | True | -1.0 | -3.66141 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | pr_auc | 0.484 | 0.92189 | False | 0.05469 | True | -1.0 | -22.59517 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | ece_15 | 0.06764 | 0.27195 | True | 0.05469 | True | -1.0 | -30.97913 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | adaptive_ece_15 | 0.06567 | 0.27228 | True | 0.05469 | True | -1.0 | -30.09751 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | brier_score | 0.14369 | 0.2698 | True | 0.05469 | True | -1.0 | -25.64639 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | selective_accuracy | 0.9837 | 0.72532 | True | 0.05469 | True | 1.0 | 31.65697 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | operational_cost | 0.15678 | 0.27468 | True | 0.05469 | True | -1.0 | -3.66141 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | pr_auc | 0.484 | 0.92459 | False | 0.05469 | True | -1.0 | -23.6661 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | ece_15 | 0.06764 | 0.27339 | True | 0.05469 | True | -1.0 | -31.0811 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | adaptive_ece_15 | 0.06567 | 0.27373 | True | 0.05469 | True | -1.0 | -30.14723 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | brier_score | 0.14369 | 0.2718 | True | 0.05469 | True | -1.0 | -25.86462 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | selective_accuracy | 0.9837 | 0.72532 | True | 0.05469 | True | 1.0 | 31.65697 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | operational_cost | 0.15678 | 0.00064 | False | 0.05469 | True | 1.0 | 4.8926 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | pr_auc | 0.484 | 0.99999 | False | 0.05469 | True | -1.0 | -34.0657 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | ece_15 | 0.06764 | 0.00122 | False | 0.05469 | True | 1.0 | 13.49866 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | adaptive_ece_15 | 0.06567 | 0.00051 | False | 0.05469 | True | 1.0 | 12.38436 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | brier_score | 0.14369 | 0.00036 | False | 0.05469 | True | 1.0 | 63.61019 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | selective_accuracy | 0.9837 | 0.99972 | False | 0.05469 | True | -0.86 | -2.33072 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | operational_cost | 0.15678 | 0.27468 | True | 0.05469 | True | -1.0 | -3.66141 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | pr_auc | 0.484 | 0.95659 | False | 0.05469 | True | -1.0 | -22.81145 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | ece_15 | 0.06764 | 0.26089 | True | 0.05469 | True | -1.0 | -31.37471 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | adaptive_ece_15 | 0.06567 | 0.26225 | True | 0.05469 | True | -1.0 | -30.65494 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | brier_score | 0.14369 | 0.25121 | True | 0.05469 | True | -1.0 | -24.83841 |
| bernoulli | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | selective_accuracy | 0.9837 | 0.72532 | True | 0.05469 | True | 1.0 | 31.65697 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | operational_cost | 0.39508 | 0.19284 | False | 0.05469 | True | 1.0 | 13.11433 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | pr_auc | 0.45887 | 0.95753 | False | 0.05469 | True | -1.0 | -37.09167 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | ece_15 | 0.12032 | 0.19074 | True | 0.05469 | True | -1.0 | -8.70972 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | adaptive_ece_15 | 0.11857 | 0.1911 | True | 0.05469 | True | -1.0 | -9.14497 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | brier_score | 0.15615 | 0.189 | True | 0.05469 | True | -1.0 | -4.86372 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | selective_accuracy | 0.94264 | 0.80716 | True | 0.05469 | True | 1.0 | 21.2726 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | operational_cost | 0.39508 | 0.19284 | False | 0.05469 | True | 1.0 | 13.11433 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | pr_auc | 0.45887 | 0.95239 | False | 0.05469 | True | -1.0 | -30.14482 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | ece_15 | 0.12032 | 0.19192 | True | 0.05469 | True | -1.0 | -8.75186 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | adaptive_ece_15 | 0.11857 | 0.19225 | True | 0.05469 | True | -1.0 | -9.16311 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | brier_score | 0.15615 | 0.19081 | True | 0.05469 | True | -1.0 | -5.00354 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | selective_accuracy | 0.94264 | 0.80716 | True | 0.05469 | True | 1.0 | 21.2726 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | operational_cost | 0.39508 | 0.00068 | False | 0.05469 | True | 1.0 | 27.57214 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | pr_auc | 0.45887 | 1.0 | False | 0.05469 | True | -1.0 | -46.48255 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | ece_15 | 0.12032 | 0.00065 | False | 0.05469 | True | 1.0 | 21.06107 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | adaptive_ece_15 | 0.11857 | 0.00036 | False | 0.05469 | True | 1.0 | 21.69804 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | brier_score | 0.15615 | 0.00022 | False | 0.05469 | True | 1.0 | 42.71255 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | selective_accuracy | 0.94264 | 0.99968 | False | 0.05469 | True | -1.0 | -22.32806 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | operational_cost | 0.39508 | 0.19284 | False | 0.05469 | True | 1.0 | 13.11433 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | pr_auc | 0.45887 | 0.97587 | False | 0.05469 | True | -1.0 | -27.74098 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | ece_15 | 0.12032 | 0.18231 | True | 0.05469 | True | -1.0 | -8.15386 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | adaptive_ece_15 | 0.11857 | 0.18386 | True | 0.05469 | True | -1.0 | -8.70087 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | brier_score | 0.15615 | 0.17439 | True | 0.05469 | True | -1.0 | -3.0639 |
| bernoulli | 0.2 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | selective_accuracy | 0.94264 | 0.80716 | True | 0.05469 | True | 1.0 | 21.2726 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B1: Oblivious | operational_cost | 0.08459 | 0.19284 | True | 0.05469 | True | -1.0 | -14.60605 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B1: Oblivious | pr_auc | 0.51473 | 0.95753 | False | 0.05469 | True | -1.0 | -27.55195 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B1: Oblivious | ece_15 | 0.08951 | 0.19074 | True | 0.05469 | True | -1.0 | -10.59186 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B1: Oblivious | adaptive_ece_15 | 0.08811 | 0.1911 | True | 0.05469 | True | -1.0 | -10.78247 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B1: Oblivious | brier_score | 0.13581 | 0.189 | True | 0.05469 | True | -1.0 | -8.08089 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B1: Oblivious | selective_accuracy | 0.99982 | 0.80716 | True | 0.05469 | True | 1.0 | 32.95564 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | operational_cost | 0.08459 | 0.19284 | True | 0.05469 | True | -1.0 | -14.60605 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | pr_auc | 0.51473 | 0.95239 | False | 0.05469 | True | -1.0 | -23.54296 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | ece_15 | 0.08951 | 0.19192 | True | 0.05469 | True | -1.0 | -10.62501 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | adaptive_ece_15 | 0.08811 | 0.19225 | True | 0.05469 | True | -1.0 | -10.79956 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | brier_score | 0.13581 | 0.19081 | True | 0.05469 | True | -1.0 | -8.13684 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | selective_accuracy | 0.99982 | 0.80716 | True | 0.05469 | True | 1.0 | 32.95564 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | operational_cost | 0.08459 | 0.00068 | False | 0.05469 | True | 1.0 | 18.00074 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | pr_auc | 0.51473 | 1.0 | False | 0.05469 | True | -1.0 | -33.24394 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | ece_15 | 0.08951 | 0.00065 | False | 0.05469 | True | 1.0 | 11.64329 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | adaptive_ece_15 | 0.08811 | 0.00036 | False | 0.05469 | True | 1.0 | 11.5215 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | brier_score | 0.13581 | 0.00022 | False | 0.05469 | True | 1.0 | 40.79549 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | selective_accuracy | 0.99982 | 0.99968 | True | 1.0 | False | 0.2 | 0.38009 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | operational_cost | 0.08459 | 0.19284 | True | 0.05469 | True | -1.0 | -14.60605 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | pr_auc | 0.51473 | 0.97587 | False | 0.05469 | True | -1.0 | -22.37175 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | ece_15 | 0.08951 | 0.18231 | True | 0.05469 | True | -1.0 | -10.1392 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | adaptive_ece_15 | 0.08811 | 0.18386 | True | 0.05469 | True | -1.0 | -10.40772 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | brier_score | 0.13581 | 0.17439 | True | 0.05469 | True | -1.0 | -6.70091 |
| bernoulli | 0.2 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | selective_accuracy | 0.99982 | 0.80716 | True | 0.05469 | True | 1.0 | 32.95564 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | operational_cost | 0.0 | 0.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | pr_auc | 1.0 | 1.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | ece_15 | 0.00091 | 0.00091 | False | 1.0 | False | 0.02 | 0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | adaptive_ece_15 | 0.00089 | 0.00089 | True | 1.0 | False | 0.0 | -0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | brier_score | 0.0 | 0.0 | False | 1.0 | False | 0.02 | 0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | selective_accuracy | 1.0 | 1.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | operational_cost | 0.0 | 0.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | pr_auc | 1.0 | 1.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | ece_15 | 0.00091 | 0.00091 | False | 1.0 | False | 0.02 | 0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | adaptive_ece_15 | 0.00089 | 0.00089 | True | 1.0 | False | 0.0 | -0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | brier_score | 0.0 | 0.0 | False | 1.0 | False | 0.02 | 0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | selective_accuracy | 1.0 | 1.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | operational_cost | 0.0 | 0.0004 | True | 1.0 | False | -0.1 | -0.44721 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | pr_auc | 1.0 | 1.0 | True | 1.0 | False | 0.3 | 0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | ece_15 | 0.00091 | 0.00017 | False | 0.05469 | True | 1.0 | 13.23169 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | adaptive_ece_15 | 0.00089 | 0.00017 | False | 0.05469 | True | 1.0 | 8.40151 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | brier_score | 0.0 | 4e-05 | True | 0.31641 | False | 0.6 | -0.43759 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | selective_accuracy | 1.0 | 0.99996 | True | 1.0 | False | 0.1 | 0.44721 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | operational_cost | 0.0 | 0.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | pr_auc | 1.0 | 1.0 | True | 1.0 | False | 0.3 | 0.0 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | ece_15 | 0.00091 | 0.00248 | True | 0.05469 | True | -1.0 | -82.69986 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | adaptive_ece_15 | 0.00089 | 0.00242 | True | 0.05469 | True | -1.0 | -40.17878 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | brier_score | 0.0 | 1e-05 | True | 0.05469 | True | -1.0 | -56.58403 |
| bernoulli | 1.0 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | selective_accuracy | 1.0 | 1.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B1: Oblivious | operational_cost | 0.0 | 0.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B1: Oblivious | pr_auc | 1.0 | 1.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B1: Oblivious | ece_15 | 1e-05 | 0.00091 | True | 0.05469 | True | -1.0 | -140.37859 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B1: Oblivious | adaptive_ece_15 | 1e-05 | 0.00089 | True | 0.05469 | True | -1.0 | -67.49814 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B1: Oblivious | brier_score | 0.0 | 0.0 | True | 0.05469 | True | -1.0 | -70.01212 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B1: Oblivious | selective_accuracy | 1.0 | 1.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | operational_cost | 0.0 | 0.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | pr_auc | 1.0 | 1.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | ece_15 | 1e-05 | 0.00091 | True | 0.05469 | True | -1.0 | -140.37859 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | adaptive_ece_15 | 1e-05 | 0.00089 | True | 0.05469 | True | -1.0 | -67.49814 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | brier_score | 0.0 | 0.0 | True | 0.05469 | True | -1.0 | -70.01212 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | selective_accuracy | 1.0 | 1.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | operational_cost | 0.0 | 0.0004 | True | 1.0 | False | -0.1 | -0.44721 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | pr_auc | 1.0 | 1.0 | True | 1.0 | False | 0.3 | 0.0 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | ece_15 | 1e-05 | 0.00017 | True | 0.05469 | True | -1.0 | -2.90726 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | adaptive_ece_15 | 1e-05 | 0.00017 | True | 0.05469 | True | -1.0 | -1.81954 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | brier_score | 0.0 | 4e-05 | True | 0.05469 | True | -1.0 | -0.44986 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | selective_accuracy | 1.0 | 0.99996 | True | 1.0 | False | 0.1 | 0.44721 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | operational_cost | 0.0 | 0.0 | False | 1.0 | False | 0.0 | 0.0 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | pr_auc | 1.0 | 1.0 | True | 1.0 | False | 0.3 | 0.0 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | ece_15 | 1e-05 | 0.00248 | True | 0.05469 | True | -1.0 | -138.35844 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | adaptive_ece_15 | 1e-05 | 0.00242 | True | 0.05469 | True | -1.0 | -67.37075 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | brier_score | 0.0 | 1e-05 | True | 0.05469 | True | -1.0 | -65.92452 |
| bernoulli | 1.0 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | selective_accuracy | 1.0 | 1.0 | False | 1.0 | False | 0.0 | 0.0 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | operational_cost | 0.27197 | 0.0 | False | 0.05469 | True | 1.0 | 39.85806 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | pr_auc | 0.61716 | 1.0 | False | 0.05469 | True | -1.0 | -19.25496 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | ece_15 | 0.0868 | 0.00133 | False | 0.05469 | True | 1.0 | 21.93111 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | adaptive_ece_15 | 0.06879 | 0.00123 | False | 0.05469 | True | 1.0 | 16.09951 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | brier_score | 0.13476 | 1e-05 | False | 0.05469 | True | 1.0 | 46.92343 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B1: Oblivious | selective_accuracy | 0.96362 | 1.0 | False | 0.05469 | True | -1.0 | -27.9894 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | operational_cost | 0.27197 | 0.0 | False | 0.05469 | True | 1.0 | 39.85806 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | pr_auc | 0.61716 | 1.0 | False | 0.05469 | True | -1.0 | -19.25496 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | ece_15 | 0.0868 | 0.00115 | False | 0.05469 | True | 1.0 | 21.98333 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | adaptive_ece_15 | 0.06879 | 0.00104 | False | 0.05469 | True | 1.0 | 16.14676 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | brier_score | 0.13476 | 0.0 | False | 0.05469 | True | 1.0 | 46.92509 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B2: Rescaling (1/p) | selective_accuracy | 0.96362 | 1.0 | False | 0.05469 | True | -1.0 | -27.9894 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | operational_cost | 0.27197 | 0.0004 | False | 0.05469 | True | 1.0 | 39.46187 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | pr_auc | 0.61716 | 1.0 | False | 0.05469 | True | -1.0 | -19.25496 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | ece_15 | 0.0868 | 0.00022 | False | 0.05469 | True | 1.0 | 22.22224 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | adaptive_ece_15 | 0.06879 | 0.00019 | False | 0.05469 | True | 1.0 | 16.34811 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | brier_score | 0.13476 | 4e-05 | False | 0.05469 | True | 1.0 | 46.89002 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B3: Sampling-Augmented | selective_accuracy | 0.96362 | 0.99996 | False | 0.05469 | True | -1.0 | -27.89268 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | operational_cost | 0.27197 | 0.0 | False | 0.05469 | True | 1.0 | 39.85806 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | pr_auc | 0.61716 | 1.0 | False | 0.05469 | True | -1.0 | -19.25496 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | ece_15 | 0.0868 | 0.0042 | False | 0.05469 | True | 1.0 | 21.16675 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | adaptive_ece_15 | 0.06879 | 0.00389 | False | 0.05469 | True | 1.0 | 15.44406 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | brier_score | 0.13476 | 0.00011 | False | 0.05469 | True | 1.0 | 46.88335 |
| periodic | 0.1 | FlowGuard (SDUM+SAFE-3WD) | B4: Tree Ensemble | selective_accuracy | 0.96362 | 1.0 | False | 0.05469 | True | -1.0 | -27.9894 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | operational_cost | 0.06832 | 0.0 | False | 0.05469 | True | 1.0 | 55.30705 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | pr_auc | 0.69164 | 1.0 | False | 0.05469 | True | -1.0 | -14.67845 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | ece_15 | 0.07838 | 0.00133 | False | 0.05469 | True | 1.0 | 8.9727 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | adaptive_ece_15 | 0.07375 | 0.00123 | False | 0.05469 | True | 1.0 | 12.41308 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | brier_score | 0.12073 | 1e-05 | False | 0.05469 | True | 1.0 | 38.52933 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B1: Oblivious | selective_accuracy | 1.0 | 1.0 | False | 1.0 | False | 0.0 | 0.0 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | operational_cost | 0.06832 | 0.0 | False | 0.05469 | True | 1.0 | 55.30705 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | pr_auc | 0.69164 | 1.0 | False | 0.05469 | True | -1.0 | -14.67845 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | ece_15 | 0.07838 | 0.00115 | False | 0.05469 | True | 1.0 | 8.99392 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | adaptive_ece_15 | 0.07375 | 0.00104 | False | 0.05469 | True | 1.0 | 12.44594 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | brier_score | 0.12073 | 0.0 | False | 0.05469 | True | 1.0 | 38.53085 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B2: Rescaling (1/p) | selective_accuracy | 1.0 | 1.0 | False | 1.0 | False | 0.0 | 0.0 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | operational_cost | 0.06832 | 0.0004 | False | 0.05469 | True | 1.0 | 44.53523 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | pr_auc | 0.69164 | 1.0 | False | 0.05469 | True | -1.0 | -14.67845 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | ece_15 | 0.07838 | 0.00022 | False | 0.05469 | True | 1.0 | 9.1022 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | adaptive_ece_15 | 0.07375 | 0.00019 | False | 0.05469 | True | 1.0 | 12.59123 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | brier_score | 0.12073 | 4e-05 | False | 0.05469 | True | 1.0 | 38.50363 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B3: Sampling-Augmented | selective_accuracy | 1.0 | 0.99996 | True | 1.0 | False | 0.1 | 0.44721 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | operational_cost | 0.06832 | 0.0 | False | 0.05469 | True | 1.0 | 55.30705 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | pr_auc | 0.69164 | 1.0 | False | 0.05469 | True | -1.0 | -14.67845 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | ece_15 | 0.07838 | 0.0042 | False | 0.05469 | True | 1.0 | 8.63627 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | adaptive_ece_15 | 0.07375 | 0.00389 | False | 0.05469 | True | 1.0 | 11.94912 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | brier_score | 0.12073 | 0.00011 | False | 0.05469 | True | 1.0 | 38.49323 |
| periodic | 0.1 | FlowGuard+Platt (Calibrated) | B4: Tree Ensemble | selective_accuracy | 1.0 | 1.0 | False | 1.0 | False | 0.0 | 0.0 |
