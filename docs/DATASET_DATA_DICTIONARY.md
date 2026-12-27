# Dataset Data Dictionary

## 1. Dataset Overview
- **Dataset:** Pump Sensor Data
- **Source:** Kaggle — `nphantawee/pump-sensor-data`
- **Rows:** 220,320 (as documented in project configuration)
- **Period:** April–August 2018
- **Frequency:** One reading per minute
- **Machine:** One pump

## 2. Sensor Features
- Original columns: `sensor_00` to `sensor_51`
- `sensor_15` is completely empty and excluded.
- **Configured sensor features:** 51
- Individual sensor units and physical meanings are not documented in the project.

## 3. Target Column
**`breakdown_flag`** is the prediction target:
- `0`: No breakdown warning
- `1`: Breakdown warning

## 4. Target Configuration
- **Mode:** `early_warning`
- **Horizon:** 1440 minutes (24 hours)
- `abnormal_state` is also supported and covers BROKEN and RECOVERING states.

## 5. Machine Status
- `NORMAL`
- `BROKEN`
- `RECOVERING`

RECOVERING rows are excluded from Phase 03 model data.

## 6. Data Preprocessing
- Missing-value sentinel: `-999.0`
- Gaps up to 30 minutes are interpolated.
- Longer gaps use the median for the same machine status.
- Outlier limits use the IQR method with a multiplier of 8.
- Phase 03 fits the median imputer and StandardScaler on the training partition.

## 7. Model Input
Phase 03 selects numeric sensor features from the configured sensor whitelist. Timestamp, status, target, and excluded features are not used as model inputs.

## 8. Data Limitations
- Sensor units and individual physical descriptions are unavailable.
- No default physical sensor ranges are assumed.
- Dataset details above are based on project configuration; raw sensor records were not independently inspected.

## 9. Source Files
- `src/config.py`
- `src/ml/data.py`
- `src/phase03_ml.py`
- `src/ml/settings.py`
