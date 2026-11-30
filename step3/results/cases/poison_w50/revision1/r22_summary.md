# GRU vs Random Forest (R2.2)

GRU run rows: 408 of 408 expected; detection rows: 720 of 720.

## Clean baseline (rate 0)

| Model | Balanced accuracy | GPS Spoofing recall | Clean-model BSR |
|---|---|---|---|
| GRU | 0.543 [0.507, 0.579] | 0.694 [0.604, 0.884] | 0.064 [0.001, 0.242] |
| RF | 0.722 [0.609, 0.817] | 0.820 [0.791, 0.853] | 0.378 [0.169, 0.720] |

## Damage (no defense): GPS Spoofing recall; balanced accuracy; BSR for the backdoor

| Attack | Rate | GRU recall | RF recall | GRU BA | RF BA | GRU BSR | RF BSR |
|---|---|---|---|---|---|---|---|
| targeted_flip | 0.1 | 0.675 [0.538, 0.924] | 0.484 [0.265, 0.724] | 0.538 [0.489, 0.582] | 0.614 [0.513, 0.683] | – | – |
| targeted_flip | 0.2 | 0.670 [0.553, 0.911] | 0.372 [0.160, 0.610] | 0.543 [0.503, 0.581] | 0.573 [0.455, 0.657] | – | – |
| targeted_flip | 0.3 | 0.625 [0.513, 0.813] | 0.163 [0.037, 0.250] | 0.522 [0.475, 0.563] | 0.506 [0.396, 0.601] | – | – |
| random_flip | 0.1 | 0.686 [0.600, 0.876] | 0.704 [0.589, 0.751] | 0.541 [0.505, 0.571] | 0.691 [0.563, 0.814] | – | – |
| random_flip | 0.2 | 0.671 [0.583, 0.831] | 0.690 [0.658, 0.711] | 0.524 [0.490, 0.542] | 0.684 [0.554, 0.785] | – | – |
| random_flip | 0.3 | 0.650 [0.587, 0.796] | 0.662 [0.594, 0.724] | 0.516 [0.490, 0.540] | 0.666 [0.529, 0.772] | – | – |
| backdoor | 0.1 | 0.666 [0.569, 0.858] | 0.755 [0.616, 0.862] | 0.532 [0.473, 0.568] | 0.696 [0.610, 0.829] | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] |
| backdoor | 0.2 | 0.634 [0.480, 0.840] | 0.779 [0.671, 0.840] | 0.515 [0.445, 0.574] | 0.694 [0.597, 0.823] | 0.999 [0.994, 1.000] | 1.000 [1.000, 1.000] |
| backdoor | 0.3 | 0.631 [0.507, 0.751] | 0.805 [0.759, 0.849] | 0.534 [0.498, 0.567] | 0.687 [0.590, 0.790] | 0.998 [0.991, 1.000] | 1.000 [1.000, 1.000] |
| clean_label | 0.1 | 0.723 [0.623, 0.898] | 0.844 [0.800, 0.880] | 0.554 [0.507, 0.596] | 0.737 [0.614, 0.830] | – | – |
| clean_label | 0.2 | 0.762 [0.610, 1.000] | 0.851 [0.800, 0.916] | 0.567 [0.501, 0.620] | 0.738 [0.626, 0.832] | – | – |
| clean_label | 0.3 | 0.735 [0.566, 0.924] | 0.854 [0.809, 0.911] | 0.547 [0.477, 0.611] | 0.740 [0.625, 0.836] | – | – |

## Poison detection: ROC-AUC mean over runs, and runs above 0.5 (direction)

| Attack | Detector | GRU AUC | GRU runs > 0.5 | RF AUC | RF runs > 0.5 |
|---|---|---|---|---|---|
| targeted_flip | loss_based | 0.912 | 36/36 | 0.976 | 36/36 |
| targeted_flip | loss_deviation | 0.729 | 31/36 | 0.970 | 36/36 |
| targeted_flip | knn_consistency | 0.877 | 36/36 | 0.926 | 36/36 |
| targeted_flip | activation_cluster | 0.960 | 36/36 | 0.100 | 0/36 |
| targeted_flip | spectral | 0.962 | 36/36 | 0.168 | 0/36 |
| random_flip | loss_based | 0.866 | 36/36 | 0.973 | 36/36 |
| random_flip | loss_deviation | 0.686 | 30/36 | 0.884 | 36/36 |
| random_flip | knn_consistency | 0.875 | 36/36 | 0.913 | 36/36 |
| random_flip | activation_cluster | 0.750 | 36/36 | 0.218 | 0/36 |
| random_flip | spectral | 0.723 | 36/36 | 0.369 | 0/36 |
| backdoor | loss_based | 0.008 | 0/36 | 0.098 | 0/36 |
| backdoor | loss_deviation | 0.579 | 18/36 | 0.373 | 0/36 |
| backdoor | knn_consistency | 0.033 | 0/36 | 0.073 | 0/36 |
| backdoor | activation_cluster | 0.763 | 29/36 | 0.963 | 36/36 |
| backdoor | spectral | 0.859 | 36/36 | 0.958 | 36/36 |
| clean_label | loss_based | 0.168 | 0/36 | 0.192 | 0/36 |
| clean_label | loss_deviation | 0.497 | 14/36 | 0.466 | 8/36 |
| clean_label | knn_consistency | 0.126 | 0/36 | 0.077 | 0/36 |
| clean_label | activation_cluster | 0.352 | 6/36 | 0.651 | 24/36 |
| clean_label | spectral | 0.304 | 4/36 | 0.648 | 30/36 |

### Does each signal reverse between label flipping and the backdoor in every run?

- GRU loss_based: flips > 0.5 in 72/72, backdoor > 0.5 in 0/36 -> reverses in every run
- RF loss_based: flips > 0.5 in 72/72, backdoor > 0.5 in 0/36 -> reverses in every run
- GRU loss_deviation: flips > 0.5 in 61/72, backdoor > 0.5 in 18/36 -> does NOT reverse in every run
- RF loss_deviation: flips > 0.5 in 72/72, backdoor > 0.5 in 0/36 -> reverses in every run
- GRU knn_consistency: flips > 0.5 in 72/72, backdoor > 0.5 in 0/36 -> reverses in every run
- RF knn_consistency: flips > 0.5 in 72/72, backdoor > 0.5 in 0/36 -> reverses in every run
- GRU activation_cluster: flips > 0.5 in 72/72, backdoor > 0.5 in 29/36 -> does NOT reverse in every run
- RF activation_cluster: flips > 0.5 in 0/72, backdoor > 0.5 in 36/36 -> reverses in every run
- GRU spectral: flips > 0.5 in 72/72, backdoor > 0.5 in 36/36 -> does NOT reverse in every run
- RF spectral: flips > 0.5 in 0/72, backdoor > 0.5 in 36/36 -> reverses in every run

## Recovery under targeted flipping, and backdoor BSR under each defense

| Metric | Rate | Defense | GRU recovery | RF recovery |
|---|---|---|---|---|
| balacc | 0.1 | filtered_retrain | 0.319 (unclipped -0.718, n=7) | 0.980 (unclipped 1.336, n=12) |
| balacc | 0.1 | relabel_retrain | 0.320 (unclipped -2.188, n=7) | 0.968 (unclipped 1.239, n=12) |
| balacc | 0.1 | trimmed_agg | 0.000 (unclipped -11.324, n=7) | 0.917 (unclipped 1.282, n=12) |
| balacc | 0.2 | filtered_retrain | 0.250 (unclipped -4.300, n=8) | 0.983 (unclipped 1.199, n=12) |
| balacc | 0.2 | relabel_retrain | 0.111 (unclipped -4.136, n=8) | 0.992 (unclipped 1.179, n=12) |
| balacc | 0.2 | trimmed_agg | 0.000 (unclipped -9.756, n=8) | 0.932 (unclipped 1.050, n=12) |
| balacc | 0.3 | filtered_retrain | 0.236 (unclipped -0.957, n=10) | 0.995 (unclipped 1.119, n=12) |
| balacc | 0.3 | relabel_retrain | 0.147 (unclipped -1.517, n=10) | 0.995 (unclipped 1.107, n=12) |
| balacc | 0.3 | trimmed_agg | 0.000 (unclipped -5.407, n=10) | 0.648 (unclipped 0.673, n=12) |
| spoof_recall | 0.1 | filtered_retrain | 0.562 (unclipped 0.700, n=8) | 0.985 (unclipped 1.037, n=12) |
| spoof_recall | 0.1 | relabel_retrain | 0.562 (unclipped -0.000, n=8) | 1.000 (unclipped 1.050, n=12) |
| spoof_recall | 0.1 | trimmed_agg | 0.125 (unclipped -5.021, n=8) | 0.945 (unclipped 0.992, n=12) |
| spoof_recall | 0.2 | filtered_retrain | 0.437 (unclipped -0.454, n=8) | 1.000 (unclipped 1.040, n=12) |
| spoof_recall | 0.2 | relabel_retrain | 0.250 (unclipped -0.224, n=8) | 1.000 (unclipped 1.044, n=12) |
| spoof_recall | 0.2 | trimmed_agg | 0.000 (unclipped -3.968, n=8) | 0.847 (unclipped 0.853, n=12) |
| spoof_recall | 0.3 | filtered_retrain | 0.412 (unclipped 0.450, n=10) | 0.987 (unclipped 1.019, n=12) |
| spoof_recall | 0.3 | relabel_retrain | 0.416 (unclipped -0.001, n=10) | 0.993 (unclipped 1.021, n=12) |
| spoof_recall | 0.3 | trimmed_agg | 0.000 (unclipped -8.373, n=10) | 0.574 (unclipped 0.574, n=12) |

| Rate | Defense | GRU backdoor BSR | RF backdoor BSR |
|---|---|---|---|
| 0.1 | none | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] |
| 0.1 | filtered_retrain | 0.657 [0.293, 1.000] | 1.000 [1.000, 1.000] |
| 0.1 | relabel_retrain | 0.656 [0.290, 1.000] | 1.000 [1.000, 1.000] |
| 0.1 | trimmed_agg | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| 0.2 | none | 0.999 [0.994, 1.000] | 1.000 [1.000, 1.000] |
| 0.2 | filtered_retrain | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| 0.2 | relabel_retrain | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| 0.2 | trimmed_agg | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| 0.3 | none | 0.998 [0.991, 1.000] | 1.000 [1.000, 1.000] |
| 0.3 | filtered_retrain | 0.996 [0.985, 1.000] | 1.000 [1.000, 1.000] |
| 0.3 | relabel_retrain | 0.997 [0.988, 1.000] | 1.000 [1.000, 1.000] |
| 0.3 | trimmed_agg | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

## Clean-data control: defense minus no defense (seed mean per airframe; mean [min, max])

| Defense | GRU ΔBA | GRU Δrecall | GRU BSR | RF ΔBA | RF Δrecall | RF BSR |
|---|---|---|---|---|---|---|
| filtered_retrain | -0.021 [-0.050, 0.008] | -0.032 [-0.173, 0.022] | 0.071 [0.000, 0.217] | 0.015 [-0.012, 0.060] | -0.004 [-0.044, 0.037] | 0.237 [0.027, 0.709] |
| relabel_retrain | -0.020 [-0.045, 0.004] | -0.023 [-0.173, 0.046] | 0.013 [0.000, 0.052] | 0.012 [-0.015, 0.045] | 0.011 [-0.022, 0.037] | 0.245 [0.028, 0.703] |
| trimmed_agg | -0.054 [-0.064, -0.043] | -0.151 [-0.204, -0.089] | 0.018 [0.000, 0.062] | 0.027 [-0.017, 0.070] | 0.025 [0.000, 0.055] | 0.234 [0.017, 0.716] |