# FlowGuard — Task 3: Data Pipeline, Temporal Splitting & Leakage Audit

**Date:** `2026-12-03`  
**Audited & Updated Modules:**
- [real_datasets.py](file:///D:/FlowGuard/flowguard/data/real_datasets.py)
- [loader.py](file:///D:/FlowGuard/flowguard/data/loader.py)
- [preprocessor.py](file:///D:/FlowGuard/flowguard/data/preprocessor.py)
- [schema.py](file:///D:/FlowGuard/flowguard/data/schema.py)
- [sdum.py](file:///D:/FlowGuard/flowguard/uncertainty/sdum.py) & [baselines.py](file:///D:/FlowGuard/flowguard/models/baselines.py)
- Regression Tests: [test_task03_data_pipeline_audit.py](file:///D:/FlowGuard/tests/test_task03_data_pipeline_audit.py)

---

## 1. Verified Defects & Corrections
1. **Dataset Availability Validation (`real_datasets.py#L145-L208`):**
   - *Original Issue:* `verify_dataset_availability()` only checked `raw_data_dir/<filename>` (missing `<dataset>/flow_csv/`) and returned `"available": len(found) > 0 or len(any_csvs) > 0`, falsely marking a dataset available if any unrelated or 0-byte CSV existed anywhere inside `raw_data_dir`.
   - *Correction:* Matches exact expected filenames recursively, skips/records 0-byte `empty_files`, flags `duplicate_files` and `unexpected_csvs`, and distinguishes `is_complete` vs `is_partial` vs `available`.
2. **Temporal Splitting & Provenance (`loader.py#L50-L315`):**
   - *Original Issue:* `pd.to_datetime()` lacked `dayfirst=True` detection for CICFlowMeter `DD/MM/YYYY` timestamps, and sequential fallbacks were not explicitly recorded in a persisted split manifest.
   - *Correction:* Added `DD/MM/YYYY` `dayfirst` detection, stable `mergesort` chronological sorting, strict `T_train < T_calib < T_test` boundary cuts, quarantine tracking (`include_quarantined_in_train=False` by default), explicit `split_strategy_used_` (`chronological_timestamp` vs `sequential_fallback` vs `stratified`), `timestamp_boundaries_`, and persisted `split_manifest.json`.
3. **Canonical Schema Naming Mismatch (`subflow_fwd_pkts` vs `subflow_fwd_packets`):**
   - *Original Issue:* `schema.py` maps raw columns to `subflow_fwd_pkts` and `subflow_bwd_pkts`, whereas `sdum.py` checked only `subflow_fwd_packets` and `baselines.py` (`ImputationBaseline`) checked `"packet" in col_l`, leaving `subflow_fwd_pkts` / `subflow_bwd_pkts` un-updated on real CSE-CIC-IDS2018 data.
   - *Correction:* Updated `sdum.py` (`_enforce_physical_constraints`) and `baselines.py` (`ImputationBaseline.impute`) to handle both `subflow_*_pkts` and `subflow_*_packets`.

---

## 2. Leakage Prevention Audit
- `load_and_standardize_csv()` replaces `Inf/-Inf` with `NaN` without pre-split median imputation.
- Timestamps are preserved through `FlowDataLoader.process_and_partition()` until chronological boundaries are cut, and then dropped as identifier columns inside `FlowDataPreprocessor.fit()` / `transform()`.
- Medians, zero-variance masks, and `0.9999` outlier clipping bounds are fitted strictly on `train`.

---

## 3. Test Verification
- **Targeted pipeline & leakage suite:** `.venv\Scripts\python -m pytest tests/test_task03_data_pipeline_audit.py tests/test_canonical_pipeline_and_leakage.py tests/test_data_pipeline.py -q -W error` -> **`11 passed in 1.91s`**.
- **Full repository suite:** `.venv\Scripts\python -m pytest tests -q -W error` -> **`151 passed in 20.67s`** (0 failures, 0 skipped, 0 warnings).
