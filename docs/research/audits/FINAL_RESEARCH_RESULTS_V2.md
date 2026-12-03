# FlowGuard: Final Reconciled Research Results (V2)

**Date:** `2026-12-03`  
**Supersedes:** `docs/research/publication_package/FINAL_RESEARCH_RESULTS.md` (preserved for historical record)  
**Source of Truth:** `tables/publication_final/*.csv`, `results/def01/def01_multiday_summary.csv`, `results/def02/FLOW_MATCHING_AUDIT.csv`, `results/def05_ece/*.csv`

---

## 1. Reconciled Findings (Verified Outputs Only)

1. **Unified 10-Seed Synthetic Benchmark (`tables/publication_final/`, seeds `[101..1010]`):**
   - **Operational Cost (`C_FN=10, C_FP=1, C_INV=0.15`):** `FlowGuard+Platt (Calibrated)` cuts cost vs uncalibrated `FlowGuard`, `B1`, `B2`, and `B4` at `bernoulli p=0.20` (`0.0846` vs `0.1928` B1/B2/B4, `0.3951` uncalibrated FlowGuard), `p=0.10` (`0.1568` vs `0.2747` B1/B2/B4), `p=0.05` (`0.2062` vs `0.4082`), and `p=0.01` (`0.2054` vs `0.6764`).
   - **Calibration (DEF-05-ECE):** `FlowGuard+Platt` reduces `ECE-15` (`0.0972 -> 0.0476` at `p=0.01`; `0.1061 -> 0.0676` at `p=0.10`) and `Log Loss` (`0.5699 -> 0.5225` at `p=0.01`; `0.4721 -> 0.4197` at `p=0.10`). Under prevalence shifts (`0.25 -> 0.01..0.50`), `platt_prior_shift` reduces `ECE-15` to `0.0002` at 1% (`Adaptive ECE-15 = 0.0063`, showing equal-width ECE understates error under 1% imbalance), but degrades under class-conditional sampling shift (`Log Loss` `0.1601 -> 0.2001`).
   - **Reconstruction:** At `bernoulli p=0.01`, `SDUM` reduces `fwd_bytes_mae` by `21.4%` (`5288.20` vs `6730.06` for `B2`). At `periodic p=0.10`, `B2` achieves lower MAE (`3.08` packets vs `7.33`).
   - **Where Baselines Win:** `B3: Sampling-Augmented` achieves lower cost (`0.0006–0.0120`) across all static Bernoulli rates (`p in {0.01..0.20}`) because it trains directly on matching sampled features; `B1`/`B2`/`B4` achieve `0.0000` cost on mild synthetic `periodic`/`asymmetric` distortions.
2. **Real `CSE-CIC-IDS2018` Multi-Day Validation (`results/def01/`, 4 days, `3,041,320` flows, 5 seeds):**
   - `within_day` seen high-rate DDoS (`21-02-2018`, `p=0.01`): `B3` beats FlowGuard (`0.0873` vs `0.2250` cost; `0.9907` vs `0.6645` F1).
   - `within_day` low-signature Infiltration (`28-02-2018`, `01-03-2018`, `p=0.01`): FlowGuard achieves `0.1711` and `0.1377` cost (`0.0388` and `0.0144` selective risk) vs `2.27–2.29` cost for `B1`–`B3` on `28-02-2018`.
   - `train_A_test_B` & `multi_day_lodo` unseen attack families (`16-02-2018` DoS, `p=0.01`): `B1`–`B3` miss nearly all unseen DoS flows (`0.0000` F1, `5.65–8.73` cost/flow), while FlowGuard routes `88.5%–99.98%` to `INVESTIGATE` (`0.1500–1.2859` cost/flow).
3. **Blocked Scopes (Explicitly Preserved):**
   - `CIC-IDS2017` cross-dataset evaluation: **BLOCKED** (`0/8` CSVs locally).
   - Physical `.pcap` packet-level validation: **BLOCKED** (`0` real `.pcap`/`.pcapng` files locally; smallest S3 archive `36.75 GB`).
4. **Test Suite:** `.venv\Scripts\python -m pytest tests -q -W error` -> **`164 passed in 22.12s`**.
