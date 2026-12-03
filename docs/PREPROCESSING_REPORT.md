# FlowGuard — Real-Dataset Preprocessing Report

**Configuration:** [preprocessing_v1.yaml](file:///D:/FlowGuard/configs/preprocessing_v1.yaml)  
**Pipeline Code:** [real_datasets.py](file:///D:/FlowGuard/flowguard/data/real_datasets.py), [preprocessor.py](file:///D:/FlowGuard/flowguard/data/preprocessor.py)  

---

## 1. Execution Summary on Real CSE-CIC-IDS2018 Data
- **Input File:** `data/raw/CSE-CIC-IDS2018/flow_csv/Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv`
- **Output Directory:** `data/processed_real_2018/` (`train.parquet`, `calibration.parquet`, `test.parquet`, `preprocessor_meta.json`)
- **CIC-IDS2017 Status:** **BLOCKED** (`data/raw/CIC-IDS2017/` has 0 CSVs; awaiting manual portal download).

## 2. Hygiene & Leakage-Free Transformations Applied
1. **Embedded Header Stripping:** Removed `25` repeated CSV header rows (`Label == "Label"`).
2. **Numeric Coercion (Pandas 3.x Safe):** Converted `StringDtype` numeric columns via `pd.to_numeric(..., errors="coerce")` using `not pd.api.types.is_numeric_dtype(df[col])`.
3. **Label Normalization:** Mapped `'Benign'` -> `BENIGN` (`0`) and `'Infilteration'` -> `ATTACK` (`1`); unknown/missing labels map to `'UNKNOWN'` and are dropped rather than silently coerced.
4. **Deferred Missing/Infinite Imputation:** Replaced `Inf/-Inf` with `NaN` (`5,838` total NaNs before split), split chronologically **before** fitting `FlowDataPreprocessor`, and fitted medians, `0.9999` outlier clipping bounds, and zero-variance pruning (`8` constant-zero columns removed) **strictly on Train**.
5. **Sentinel Preservation:** Excluded `init_win_bytes_fwd` and `init_win_bytes_bwd` from `clip(lower=0.0)` so `-1` absent-window sentinels remain intact.
6. **Resulting Active Feature Count:** `69` numeric features (`0` post-split NaNs).
