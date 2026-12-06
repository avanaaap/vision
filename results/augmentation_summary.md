| Augmentation | AdaBN | n | CheXpert test macro | NIH test macro | NIH cardiomegaly | NIH pleural_effusion | NIH pneumothorax | Drop |
|---|---|---|---|---|---|---|---|---|
| baseline | OFF | 3 | 0.894 ± 0.003 | 0.753 ± 0.013 | 0.757 ± 0.016 | 0.757 ± 0.011 | 0.746 ± 0.021 | 0.141 ± 0.015 |
| baseline | ON | 3 | 0.894 ± 0.003 | 0.750 ± 0.018 | 0.743 ± 0.028 | 0.750 ± 0.012 | 0.758 ± 0.019 | 0.144 ± 0.020 |
| mild | OFF | 3 | 0.892 ± 0.004 | 0.753 ± 0.004 | 0.747 ± 0.009 | 0.769 ± 0.005 | 0.744 ± 0.018 | 0.139 ± 0.004 |
| mild | ON | 3 | 0.892 ± 0.004 | 0.755 ± 0.009 | 0.745 ± 0.012 | 0.759 ± 0.003 | 0.762 ± 0.018 | 0.137 ± 0.009 |
| strong | OFF | 3 | 0.892 ± 0.002 | 0.760 ± 0.005 | 0.763 ± 0.011 | 0.757 ± 0.007 | 0.760 ± 0.018 | 0.132 ± 0.007 |
| strong | ON | 3 | 0.892 ± 0.002 | 0.764 ± 0.001 | 0.766 ± 0.009 | 0.755 ± 0.011 | 0.770 ± 0.016 | 0.129 ± 0.002 |

Mean ± sample std over seeds. CheXpert test is always scored with source BN statistics; Drop = CheXpert internal test macro-AUROC − NIH test macro-AUROC.
