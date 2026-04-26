# Ablation Study Results

| Configuration | RMSE[v] | MAE[v] | AbsRel[v] | SqRel[v] | delta1 (1.25)[^] | delta2[^] | delta3[^] |
|---|---|---|---|---|---|---|---|
| Camera Only (baseline) | 7.450 | 4.725 | 0.3332 | 2.1645 | 0.425 | 0.730 | 0.935 |
| + Radar (XYZ), Concat | 5.681 | 3.420 | 0.2036 | 1.1949 | 0.613 | 0.932 | 0.988 |
| + Radar (XYZ+RCS+Vel), Concat | 16.603 | 15.126 | 1.8787 | 37.7342 | 0.144 | 0.284 | 0.396 |
| + Radar (XYZ), Cross-Attn | 6.785 | 5.587 | 0.6161 | 4.5702 | 0.334 | 0.570 | 0.730 |
| + Radar (Full), Cross-Attn | 7.052 | 5.904 | 0.6431 | 4.9124 | 0.290 | 0.550 | 0.715 |
