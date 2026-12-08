# Results

2205 cycles, 275 features per cycle.

Macro-F1 under three validation schemes (5 folds each):

| Component | Classes | Model | Shuffled stratified | Segment-grouped | Contiguous blocks |
|---|---|---|---|---|---|
| cooler | 3 | random_forest | 0.998 | 0.992 | 0.841 |
| cooler | 3 | xgboost | 0.999 | 0.917 | 0.828 |
| valve | 4 | random_forest | 0.996 | 0.996 | 0.989 |
| valve | 4 | xgboost | 0.998 | 0.991 | 0.984 |
| pump_leak | 3 | random_forest | 0.998 | 0.969 | 0.937 |
| pump_leak | 3 | xgboost | 0.998 | 0.963 | 0.958 |
| accumulator | 4 | random_forest | 0.989 | 0.089 | 0.152 |
| accumulator | 4 | xgboost | 0.991 | 0.093 | 0.224 |

14 experiment segments (runs of constant cooler + accumulator setting).

## Sensor-family ablation (RF, segment-grouped macro-F1)

| Sensor family | cooler | valve | pump_leak | accumulator |
|---|---|---|---|---|
| pressure | 0.86 | 1.00 | 0.76 | 0.10 |
| motor_power | 0.89 | 0.59 | 0.76 | 0.07 |
| flow | 0.84 | 0.89 | 0.95 | 0.10 |
| temperature | 0.88 | 0.28 | 0.45 | 0.09 |
| vibration | 0.93 | 0.27 | 0.52 | 0.13 |
| virtual (CE, CP, SE) | 1.00 | 0.75 | 0.98 | 0.09 |

## Most important features (RF, all data)

- **cooler**: CE_seg3, CP_seg4, CE_mean, CE_seg2, CE_min
- **valve**: PS2_skew, PS2_seg0, PS2_kurt, FS1_seg0, PS3_seg0
- **pump_leak**: FS1_seg5, SE_seg3, SE_seg4, FS1_seg2, SE_seg2
- **accumulator**: PS1_band1, PS1_band0, FS1_skew, PS1_band3, PS3_seg0
