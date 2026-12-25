# Stress benchmark: results

Written by `stress_report.py` from `results/`. Not edited by hand. The protocol is in [PROTOCOL.md](PROTOCOL.md); what the numbers allow one to say is in [README.md](README.md).

- Commit of the run: `4774c0b807516d1555198c597336586f2e24c417`, uncommitted changes: false
- hcbr 0.2.0 (extension SHA-256 `44d984dde0355083bec83e092c4c9c941260d76786588feb6611a5666a6e675f`), Python 3.12.9, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, scikit-learn 1.10.0, LightGBM 4.7.0
- macOS-15.7.1-arm64-arm-64bit, 6 processes, 8535.8 s, 0 repetitions read from a checkpoint of an earlier start at the same commit
- 30600 lines on 30 datasets, 7100 lines on made-up problems

A value is the mean over the decision repetitions. A difference is resolved when its mean over the decision repetitions is at least 0.01 and at least 3 standard errors from zero, with the standard deviation of the same difference over the noise repetitions.

## Datasets

### Predictions

| prediction | statement | found | held |
| --- | --- | --- | --- |
| T1 | `gbt` is resolved above `hcbr` in AUC on at least 20 of 30 datasets | 23 of 30 | yes |
| T2 | `lr` is resolved above `hcbr` in AUC on at least 15 of 30 datasets | 28 of 30 | yes |
| T3 | `hcbr_cut` is resolved above `hcbr` in MCC on at least 8 of 15 datasets | 3 of 15 | no |
| T4 | `hcbr` is resolved above `hcbr_raw` in AUC on at least 15 of 30 datasets | 16 of 30 | yes |

Arms that are one and the same on a dataset, where its columns of numbers have too few distinct values for the number of intervals to matter. No difference between them can be resolved there, which bears on T4:

- `hcbr` and `hcbr_raw` gave the same answers and scores on every fold of 4 datasets: Amazon_employee_access, in_vehicle_coupon_recommendation, coil2000_insurance_policies, NATICUSdroid.
- `hcbr` and `hcbr_b64` gave the same answers and scores on every fold of 4 datasets: Amazon_employee_access, in_vehicle_coupon_recommendation, coil2000_insurance_policies, NATICUSdroid.
- `hcbr` and `hcbr_b4` gave the same answers and scores on every fold of 2 datasets: Amazon_employee_access, NATICUSdroid.

### Every arm, over the datasets

In MCC an arm answers where it cuts. The arms named `_cut` choose their cut on the training rows; the others cut where their library does (`hcbr`: a support of 0). The rank in MCC is among the 17 arms, and sets arms with a chosen cut next to arms without. An arm with a cut has the scores, and so the AUC, of the arm it cuts: the rank in AUC is among the 13 others.

| arm | AUC mean | AUC median | AUC rank | MCC mean | MCC median | MCC rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hcbr` | 0.7806 | 0.7662 | 8.33 | 0.3488 | 0.3192 | 10.07 |
| `hcbr_0` | 0.7557 | 0.7323 | 10.23 | 0.2546 | 0.2222 | 13.93 |
| `hcbr_5` | 0.7691 | 0.7626 | 9.67 | 0.3422 | 0.3405 | 11.87 |
| `hcbr_same` | 0.7811 | 0.7652 | 8.03 | 0.3476 | 0.3157 | 10.53 |
| `hcbr_cut` | 0.7806 | 0.7662 | as `hcbr` | 0.3540 | 0.3446 | 10.10 |
| `hcbr_raw` | 0.7428 | 0.7185 | 10.67 | 0.2963 | 0.2514 | 13.00 |
| `hcbr_b4` | 0.7663 | 0.7323 | 9.07 | 0.3262 | 0.2829 | 11.13 |
| `hcbr_b64` | 0.7704 | 0.7578 | 9.53 | 0.3361 | 0.2906 | 11.70 |
| `hcbr_cv` | 0.7936 | 0.7747 | 6.33 | 0.3586 | 0.3415 | 8.83 |
| `nb` | 0.7973 | 0.7852 | 5.93 | 0.3658 | 0.3636 | 7.92 |
| `nb_cut` | 0.7973 | 0.7852 | as `nb` | 0.3836 | 0.3849 | 7.07 |
| `lr` | 0.8238 | 0.8078 | 2.67 | 0.3497 | 0.3212 | 9.53 |
| `lr_cut` | 0.8238 | 0.8078 | as `lr` | 0.4394 | 0.4224 | 3.10 |
| `lr_raw` | 0.8146 | 0.8039 | 3.97 | 0.3409 | 0.3397 | 9.70 |
| `rf` | 0.8251 | 0.8158 | 3.53 | 0.4217 | 0.3959 | 6.28 |
| `gbt` | 0.8310 | 0.8112 | 3.03 | 0.4476 | 0.4229 | 5.23 |
| `gbt_cut` | 0.8310 | 0.8112 | as `gbt` | 0.4765 | 0.4623 | 3.00 |

### Comparisons, AUC

| difference | resolved for the first | for the second | not resolved | mean | median |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hcbr` - `gbt` | 2 | 23 | 5 | -0.0505 | -0.0424 |
| `hcbr` - `rf` | 3 | 23 | 4 | -0.0445 | -0.0383 |
| `hcbr` - `lr_raw` | 2 | 25 | 3 | -0.0340 | -0.0342 |
| `hcbr` - `lr` | 0 | 28 | 2 | -0.0432 | -0.0355 |
| `hcbr` - `nb` | 3 | 19 | 8 | -0.0168 | -0.0168 |
| `hcbr` - `hcbr_0` | 17 | 5 | 8 | +0.0248 | +0.0135 |
| `hcbr` - `hcbr_raw` | 16 | 0 | 14 | +0.0377 | +0.0123 |
| `hcbr_cv` - `gbt` | 2 | 22 | 6 | -0.0375 | -0.0303 |
| `hcbr_cv` - `hcbr` | 13 | 0 | 17 | +0.0130 | +0.0070 |
| `hcbr_cut` - `hcbr` | 0 | 0 | 30 | +0.0000 | +0.0000 |
| `hcbr_5` - `hcbr` | 5 | 17 | 8 | -0.0114 | -0.0141 |
| `hcbr_same` - `hcbr` | 1 | 0 | 29 | +0.0005 | +0.0000 |
| `hcbr_b4` - `hcbr` | 4 | 11 | 15 | -0.0142 | -0.0024 |
| `hcbr_b64` - `hcbr` | 1 | 10 | 19 | -0.0101 | -0.0056 |
| `lr` - `lr_raw` | 9 | 5 | 16 | +0.0092 | +0.0016 |

### Comparisons, MCC

Between HCBR and another method, the comparisons of like with like are the last three, between arms that choose their cut the same way. `hcbr` minus `gbt`, `rf`, `lr_raw`, `lr` or `nb` sets a support cut at 0 against a probability cut at one half, and describes where each cuts as much as how each ranks.

| difference | resolved for the first | for the second | not resolved | mean | median |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hcbr` - `gbt` | 4 | 21 | 5 | -0.0987 | -0.0713 |
| `hcbr` - `rf` | 6 | 19 | 5 | -0.0729 | -0.0612 |
| `hcbr` - `lr_raw` | 11 | 14 | 5 | +0.0080 | -0.0174 |
| `hcbr` - `lr` | 10 | 16 | 4 | -0.0009 | -0.0367 |
| `hcbr` - `nb` | 8 | 19 | 3 | -0.0169 | -0.0284 |
| `hcbr` - `hcbr_0` | 21 | 2 | 7 | +0.0942 | +0.0543 |
| `hcbr` - `hcbr_raw` | 15 | 3 | 12 | +0.0525 | +0.0128 |
| `hcbr_cv` - `gbt` | 4 | 21 | 5 | -0.0890 | -0.0605 |
| `hcbr_cv` - `hcbr` | 11 | 4 | 15 | +0.0097 | +0.0073 |
| `hcbr_cut` - `hcbr` | 5 | 1 | 24 | +0.0052 | -0.0012 |
| `hcbr_5` - `hcbr` | 4 | 12 | 14 | -0.0066 | -0.0099 |
| `hcbr_same` - `hcbr` | 2 | 3 | 25 | -0.0013 | -0.0013 |
| `hcbr_b4` - `hcbr` | 4 | 11 | 15 | -0.0226 | -0.0060 |
| `hcbr_b64` - `hcbr` | 2 | 14 | 14 | -0.0128 | -0.0089 |
| `lr` - `lr_raw` | 11 | 7 | 12 | +0.0088 | -0.0006 |
| `hcbr_cut` - `gbt_cut` | 1 | 26 | 3 | -0.1225 | -0.1061 |
| `hcbr_cut` - `lr_cut` | 0 | 29 | 1 | -0.0854 | -0.0659 |
| `hcbr_cut` - `nb_cut` | 5 | 21 | 4 | -0.0296 | -0.0297 |

The same three comparisons on the datasets where the cut of neither arm is misplaced, by the rule under "Where the cuts fell":

| difference | datasets | resolved for the first | for the second | not resolved | mean | median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hcbr_cut` - `gbt_cut` | 29 | 1 | 25 | 3 | -0.1211 | -0.0988 |
| `hcbr_cut` - `lr_cut` | 29 | 0 | 28 | 1 | -0.0833 | -0.0593 |
| `hcbr_cut` - `nb_cut` | 28 | 4 | 20 | 4 | -0.0304 | -0.0297 |

### AUC of each arm on each dataset

| dataset | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `hcbr_raw` | `hcbr_b4` | `hcbr_b64` | `hcbr_cv` | `nb` | `nb_cut` | `lr` | `lr_cut` | `lr_raw` | `rf` | `gbt` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | 0.6662 | 0.6901 | 0.6522 | 0.6597 | 0.6662 | 0.6452 | 0.6981 | 0.6314 | 0.6893 | 0.6985 | 0.6985 | 0.7173 | 0.7173 | 0.7515 | 0.6801 | 0.7017 | 0.7017 |
| diabetes | 0.7892 | 0.7549 | 0.7661 | 0.7927 | 0.7892 | 0.6590 | 0.7989 | 0.7278 | 0.8075 | 0.8123 | 0.8123 | 0.8027 | 0.8027 | 0.8296 | 0.8230 | 0.8000 | 0.8000 |
| credit-g | 0.7612 | 0.7454 | 0.7411 | 0.7599 | 0.7612 | 0.7496 | 0.7687 | 0.7498 | 0.7589 | 0.7840 | 0.7840 | 0.7811 | 0.7811 | 0.7869 | 0.7815 | 0.7583 | 0.7583 |
| qsar-biodeg | 0.8921 | 0.8501 | 0.9105 | 0.8881 | 0.8921 | 0.8838 | 0.8941 | 0.8833 | 0.9080 | 0.8973 | 0.8973 | 0.9180 | 0.9180 | 0.9245 | 0.9325 | 0.9274 | 0.9274 |
| Fitness_Club | 0.7771 | 0.6519 | 0.7629 | 0.7765 | 0.7771 | 0.7628 | 0.7297 | 0.7675 | 0.7921 | 0.7931 | 0.7931 | 0.7984 | 0.7984 | 0.8132 | 0.7799 | 0.7716 | 0.7716 |
| Is-this-a-good-customer | 0.6926 | 0.7002 | 0.6395 | 0.6912 | 0.6926 | 0.6861 | 0.7018 | 0.6863 | 0.7099 | 0.7231 | 0.7231 | 0.7289 | 0.7289 | 0.7369 | 0.7289 | 0.7020 | 0.7020 |
| Marketing_Campaign | 0.8340 | 0.7462 | 0.8261 | 0.8401 | 0.8340 | 0.8137 | 0.8489 | 0.8157 | 0.8452 | 0.7910 | 0.7910 | 0.8638 | 0.8638 | 0.8723 | 0.8696 | 0.8858 | 0.8858 |
| hazelnut-spread-contaminant-detection | 0.9099 | 0.8974 | 0.9177 | 0.9064 | 0.9099 | 0.6869 | 0.8999 | 0.8937 | 0.9157 | 0.8917 | 0.8917 | 0.9297 | 0.9297 | 0.9527 | 0.9579 | 0.9737 | 0.9737 |
| seismic-bumps | 0.7543 | 0.7627 | 0.6660 | 0.7558 | 0.7543 | 0.7305 | 0.7323 | 0.7529 | 0.7538 | 0.7698 | 0.7698 | 0.7673 | 0.7673 | 0.7675 | 0.7392 | 0.7226 | 0.7226 |
| Bioresponse | 0.7198 | 0.7105 | 0.7623 | 0.7199 | 0.7198 | 0.7263 | 0.7133 | 0.7252 | 0.7610 | 0.7232 | 0.7232 | 0.8516 | 0.8516 | 0.8369 | 0.8720 | 0.8685 | 0.8685 |
| churn | 0.8251 | 0.7939 | 0.7919 | 0.8293 | 0.8251 | 0.7106 | 0.7324 | 0.8257 | 0.8261 | 0.8397 | 0.8397 | 0.8651 | 0.8651 | 0.8233 | 0.9158 | 0.9190 | 0.9190 |
| polish_companies_bankruptcy | 0.8444 | 0.8212 | 0.8449 | 0.8367 | 0.8444 | 0.6465 | 0.8457 | 0.8310 | 0.8433 | 0.8410 | 0.8410 | 0.8564 | 0.8564 | 0.8734 | 0.9023 | 0.9560 | 0.9560 |
| taiwanese_bankruptcy_prediction | 0.9013 | 0.9245 | 0.9187 | 0.9248 | 0.9013 | 0.7359 | 0.9201 | 0.8043 | 0.9225 | 0.9296 | 0.9296 | 0.9343 | 0.9343 | 0.9178 | 0.9350 | 0.9403 | 0.9403 |
| NATICUSdroid | 0.9720 | 0.9576 | 0.9739 | 0.9714 | 0.9720 | 0.9720 | 0.9720 | 0.9720 | 0.9739 | 0.9714 | 0.9714 | 0.9805 | 0.9805 | 0.9805 | 0.9768 | 0.9845 | 0.9845 |
| coil2000_insurance_policies | 0.7091 | 0.7040 | 0.6837 | 0.7125 | 0.7091 | 0.7091 | 0.7112 | 0.7091 | 0.7088 | 0.7244 | 0.7244 | 0.7437 | 0.7437 | 0.7369 | 0.6987 | 0.7343 | 0.7343 |
| Bank_Customer_Churn | 0.7829 | 0.7439 | 0.7856 | 0.7744 | 0.7829 | 0.7898 | 0.8079 | 0.7706 | 0.8075 | 0.8325 | 0.8325 | 0.8431 | 0.8431 | 0.7671 | 0.8524 | 0.8571 | 0.8571 |
| heloc | 0.7641 | 0.6978 | 0.7343 | 0.7639 | 0.7641 | 0.7598 | 0.7466 | 0.7655 | 0.7650 | 0.7694 | 0.7694 | 0.7946 | 0.7946 | 0.7815 | 0.7911 | 0.7876 | 0.7876 |
| jm1 | 0.6696 | 0.6836 | 0.6479 | 0.6706 | 0.6696 | 0.6775 | 0.6553 | 0.6754 | 0.6887 | 0.6995 | 0.6995 | 0.7145 | 0.7145 | 0.7131 | 0.7491 | 0.7382 | 0.7382 |
| E-CommereShippingData | 0.7300 | 0.6494 | 0.7143 | 0.7305 | 0.7300 | 0.6998 | 0.7010 | 0.7375 | 0.7377 | 0.7355 | 0.7355 | 0.7385 | 0.7385 | 0.7270 | 0.7382 | 0.7378 | 0.7378 |
| online_shoppers_intention | 0.8504 | 0.8761 | 0.8101 | 0.8548 | 0.8504 | 0.8423 | 0.7034 | 0.8725 | 0.8850 | 0.8679 | 0.8679 | 0.9035 | 0.9035 | 0.8977 | 0.9260 | 0.9292 | 0.9292 |
| in_vehicle_coupon_recommendation | 0.6692 | 0.6579 | 0.6459 | 0.6697 | 0.6692 | 0.6692 | 0.6643 | 0.6692 | 0.6691 | 0.7010 | 0.7010 | 0.7386 | 0.7386 | 0.7368 | 0.8086 | 0.8223 | 0.8223 |
| HR_Analytics_Job_Change_of_Data_Scientists | 0.6896 | 0.7134 | 0.6791 | 0.6896 | 0.6896 | 0.6624 | 0.6898 | 0.6924 | 0.7401 | 0.7791 | 0.7791 | 0.7972 | 0.7972 | 0.7979 | 0.7881 | 0.7971 | 0.7971 |
| credit_card_clients_default | 0.7019 | 0.7048 | 0.7036 | 0.6961 | 0.7019 | 0.6798 | 0.6447 | 0.6898 | 0.7058 | 0.7504 | 0.7504 | 0.7738 | 0.7738 | 0.7240 | 0.7654 | 0.7789 | 0.7789 |
| Amazon_employee_access | 0.7512 | 0.6235 | 0.7829 | 0.7514 | 0.7512 | 0.7512 | 0.7512 | 0.7512 | 0.7829 | 0.7864 | 0.7864 | 0.8509 | 0.8509 | 0.8278 | 0.8344 | 0.8462 | 0.8462 |
| bank-marketing | 0.6697 | 0.7123 | 0.7054 | 0.6687 | 0.6697 | 0.6768 | 0.6791 | 0.6642 | 0.7225 | 0.7297 | 0.7297 | 0.7536 | 0.7536 | 0.7453 | 0.7258 | 0.7574 | 0.7574 |
| kddcup09_appetency | 0.7682 | 0.7206 | 0.7366 | 0.7665 | 0.7682 | 0.7635 | 0.7562 | 0.7626 | 0.7666 | 0.6823 | 0.6823 | 0.8129 | 0.8129 | 0.8099 | 0.7237 | 0.7580 | 0.7580 |
| Diabetes130US | 0.6114 | 0.6119 | 0.5813 | 0.6140 | 0.6114 | 0.6080 | 0.6027 | 0.6075 | 0.6097 | 0.6455 | 0.6455 | 0.6566 | 0.6566 | 0.6577 | 0.6297 | 0.6284 | 0.6284 |
| APSFailure | 0.9716 | 0.8825 | 0.9769 | 0.9772 | 0.9716 | 0.9587 | 0.9604 | 0.9678 | 0.9779 | 0.9723 | 0.9723 | 0.9869 | 0.9869 | 0.9848 | 0.9895 | 0.9904 | 0.9904 |
| customer_satisfaction_in_airline | 0.9468 | 0.8999 | 0.9274 | 0.9456 | 0.9468 | 0.9283 | 0.9480 | 0.9391 | 0.9480 | 0.9372 | 0.9372 | 0.9651 | 0.9651 | 0.9643 | 0.9925 | 0.9926 | 0.9926 |
| GiveMeSomeCredit | 0.7919 | 0.7833 | 0.7850 | 0.7938 | 0.7919 | 0.7003 | 0.7128 | 0.7721 | 0.7848 | 0.8405 | 0.8405 | 0.8449 | 0.8449 | 0.6989 | 0.8449 | 0.8639 | 0.8639 |

### MCC of each arm on each dataset

| dataset | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `hcbr_raw` | `hcbr_b4` | `hcbr_b64` | `hcbr_cv` | `nb` | `nb_cut` | `lr` | `lr_cut` | `lr_raw` | `rf` | `gbt` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | 0.2141 | 0.2248 | 0.2075 | 0.1856 | 0.2175 | 0.1906 | 0.2837 | 0.1593 | 0.2270 | 0.2605 | 0.2575 | 0.1235 | 0.2917 | 0.1763 | 0.2328 | 0.2562 | 0.2635 |
| diabetes | 0.3975 | 0.3501 | 0.3774 | 0.4083 | 0.3912 | 0.1999 | 0.4179 | 0.3041 | 0.4366 | 0.4397 | 0.4344 | 0.1852 | 0.4172 | 0.4720 | 0.4550 | 0.4148 | 0.4265 |
| credit-g | 0.3450 | 0.3267 | 0.3186 | 0.3387 | 0.3420 | 0.3277 | 0.3571 | 0.3217 | 0.3526 | 0.3868 | 0.3968 | 0.2671 | 0.3748 | 0.3677 | 0.3547 | 0.3533 | 0.3526 |
| qsar-biodeg | 0.5902 | 0.4006 | 0.6358 | 0.5878 | 0.5865 | 0.5818 | 0.5983 | 0.5719 | 0.6326 | 0.6014 | 0.5941 | 0.6715 | 0.6670 | 0.6896 | 0.7030 | 0.6982 | 0.6853 |
| Fitness_Club | 0.3818 | 0.1264 | 0.3541 | 0.3786 | 0.3666 | 0.3488 | 0.2765 | 0.3698 | 0.3916 | 0.4098 | 0.4013 | 0.4206 | 0.4195 | 0.4218 | 0.4016 | 0.3720 | 0.3712 |
| Is-this-a-good-customer | 0.1688 | 0.1871 | 0.1130 | 0.1614 | 0.1572 | 0.1744 | 0.1692 | 0.1779 | 0.1973 | 0.1797 | 0.2090 | 0.0072 | 0.2087 | 0.0051 | 0.0869 | 0.1310 | 0.1948 |
| Marketing_Campaign | 0.4193 | 0.2867 | 0.4190 | 0.4388 | 0.4178 | 0.3893 | 0.4457 | 0.3943 | 0.4446 | 0.3697 | 0.3673 | 0.4218 | 0.4771 | 0.4562 | 0.4277 | 0.4692 | 0.5054 |
| hazelnut-spread-contaminant-detection | 0.6745 | 0.6309 | 0.6761 | 0.6721 | 0.6744 | 0.2622 | 0.6423 | 0.6368 | 0.6730 | 0.5768 | 0.6387 | 0.7144 | 0.7098 | 0.7781 | 0.7861 | 0.8340 | 0.8337 |
| seismic-bumps | 0.2073 | 0.1788 | 0.1386 | 0.1892 | 0.2039 | 0.1975 | 0.1987 | 0.2062 | 0.1924 | 0.2384 | 0.2340 | 0.0043 | 0.2248 | 0.0064 | 0.0499 | 0.1117 | 0.1511 |
| Bioresponse | 0.2933 | 0.0000 | 0.3884 | 0.2928 | 0.3170 | 0.3381 | 0.2867 | 0.3031 | 0.3891 | 0.3270 | 0.3390 | 0.5489 | 0.5452 | 0.5311 | 0.5908 | 0.5869 | 0.5848 |
| churn | 0.4055 | 0.3173 | 0.3838 | 0.4156 | 0.4125 | 0.2742 | 0.2821 | 0.4035 | 0.4031 | 0.4746 | 0.4625 | 0.4069 | 0.5063 | 0.2793 | 0.8114 | 0.8177 | 0.8188 |
| polish_companies_bankruptcy | 0.3942 | 0.1820 | 0.3551 | 0.3591 | 0.3819 | 0.1062 | 0.3754 | 0.3707 | 0.3666 | 0.3398 | 0.3729 | 0.2840 | 0.4151 | 0.3564 | 0.3758 | 0.6971 | 0.6970 |
| taiwanese_bankruptcy_prediction | 0.3574 | 0.1130 | 0.3506 | 0.3768 | 0.3472 | 0.1399 | 0.3684 | 0.2780 | 0.1649 | 0.3364 | 0.3988 | 0.2324 | 0.4253 | 0.1578 | 0.3292 | 0.3803 | 0.4604 |
| NATICUSdroid | 0.8126 | 0.6504 | 0.8196 | 0.8101 | 0.8202 | 0.8126 | 0.8126 | 0.8126 | 0.8196 | 0.8205 | 0.8395 | 0.8560 | 0.8549 | 0.8560 | 0.8486 | 0.8718 | 0.8712 |
| coil2000_insurance_policies | 0.1402 | 0.1229 | 0.1154 | 0.1430 | 0.1519 | 0.1402 | 0.1572 | 0.1402 | 0.1428 | 0.1690 | 0.1671 | 0.0000 | 0.1897 | 0.0396 | 0.0707 | 0.0815 | 0.1708 |
| Bank_Customer_Churn | 0.3909 | 0.3043 | 0.3986 | 0.3724 | 0.3832 | 0.4154 | 0.4317 | 0.3664 | 0.4213 | 0.4643 | 0.4609 | 0.4826 | 0.4948 | 0.2212 | 0.5182 | 0.5274 | 0.5245 |
| heloc | 0.3927 | 0.2887 | 0.3647 | 0.3915 | 0.3893 | 0.3911 | 0.3635 | 0.3977 | 0.3938 | 0.4147 | 0.4133 | 0.4503 | 0.4472 | 0.4302 | 0.4450 | 0.4381 | 0.4359 |
| jm1 | 0.1887 | 0.2151 | 0.1732 | 0.1839 | 0.2205 | 0.2025 | 0.1832 | 0.2043 | 0.2429 | 0.2478 | 0.2497 | 0.1882 | 0.2618 | 0.1954 | 0.2710 | 0.2428 | 0.2946 |
| E-CommereShippingData | 0.2600 | 0.1987 | 0.2533 | 0.2605 | 0.4383 | 0.2104 | 0.2461 | 0.2707 | 0.2706 | 0.4042 | 0.4824 | 0.2991 | 0.4903 | 0.0951 | 0.3287 | 0.3434 | 0.5058 |
| online_shoppers_intention | 0.4619 | 0.5572 | 0.4378 | 0.4620 | 0.4632 | 0.4470 | 0.1785 | 0.4955 | 0.5399 | 0.4908 | 0.4868 | 0.5002 | 0.5883 | 0.4464 | 0.5994 | 0.5953 | 0.6073 |
| in_vehicle_coupon_recommendation | 0.2589 | 0.2196 | 0.2477 | 0.2601 | 0.2540 | 0.2589 | 0.2535 | 0.2589 | 0.2587 | 0.2952 | 0.2933 | 0.3539 | 0.3567 | 0.3544 | 0.4658 | 0.4882 | 0.4868 |
| HR_Analytics_Job_Change_of_Data_Scientists | 0.2805 | 0.2683 | 0.2719 | 0.2834 | 0.2845 | 0.2192 | 0.2905 | 0.2652 | 0.3061 | 0.3988 | 0.4204 | 0.3383 | 0.4912 | 0.3413 | 0.3905 | 0.4310 | 0.4872 |
| credit_card_clients_default | 0.2668 | 0.2583 | 0.2748 | 0.2595 | 0.2627 | 0.2439 | 0.1862 | 0.2430 | 0.2668 | 0.3575 | 0.3566 | 0.3730 | 0.4139 | 0.3382 | 0.3916 | 0.4016 | 0.4129 |
| Amazon_employee_access | 0.2689 | 0.0920 | 0.3304 | 0.2899 | 0.2725 | 0.2689 | 0.2689 | 0.2689 | 0.3304 | 0.1615 | 0.2379 | 0.3041 | 0.4340 | 0.2810 | 0.4002 | 0.4583 | 0.4642 |
| bank-marketing | 0.2195 | 0.1933 | 0.2245 | 0.2176 | 0.1739 | 0.2199 | 0.2013 | 0.2086 | 0.1605 | 0.2350 | 0.2870 | 0.2959 | 0.3205 | 0.2966 | 0.2844 | 0.3063 | 0.3382 |
| kddcup09_appetency | 0.0857 | 0.0865 | 0.0687 | 0.0831 | 0.1234 | 0.0751 | 0.0556 | 0.0745 | 0.0844 | 0.0000 | 0.0485 | 0.0018 | 0.1500 | 0.0038 | 0.0000 | 0.0384 | 0.1198 |
| Diabetes130US | 0.0807 | 0.0184 | 0.0612 | 0.0851 | 0.0912 | 0.0757 | 0.0731 | 0.0738 | 0.0416 | 0.0942 | 0.1193 | 0.0174 | 0.1432 | 0.0385 | 0.0167 | 0.0538 | 0.1142 |
| APSFailure | 0.4871 | 0.0111 | 0.5523 | 0.4932 | 0.4890 | 0.4769 | 0.4645 | 0.5104 | 0.5787 | 0.4123 | 0.4728 | 0.6973 | 0.7103 | 0.6586 | 0.8074 | 0.8100 | 0.8121 |
| customer_satisfaction_in_airline | 0.7453 | 0.5612 | 0.6852 | 0.7438 | 0.7123 | 0.7033 | 0.7528 | 0.7215 | 0.7521 | 0.7209 | 0.7226 | 0.8058 | 0.8057 | 0.8041 | 0.9096 | 0.9057 | 0.9059 |
| GiveMeSomeCredit | 0.2756 | 0.2685 | 0.2683 | 0.2835 | 0.2746 | 0.1984 | 0.1657 | 0.2729 | 0.2749 | 0.3458 | 0.3438 | 0.2388 | 0.3471 | 0.1272 | 0.2984 | 0.3108 | 0.3987 |

### `hcbr` - `gbt` on each dataset, AUC

| dataset | mean | sigma | z | resolved |
| --- | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | -0.0355 | 0.0239 | -4.7 | yes, `gbt` |
| diabetes | -0.0108 | 0.0125 | -2.7 | no |
| credit-g | +0.0029 | 0.0118 | +0.8 | no |
| qsar-biodeg | -0.0353 | 0.0050 | -22.3 | yes, `gbt` |
| Fitness_Club | +0.0055 | 0.0069 | +2.5 | no |
| Is-this-a-good-customer | -0.0094 | 0.0193 | -1.5 | no |
| Marketing_Campaign | -0.0517 | 0.0081 | -20.1 | yes, `gbt` |
| hazelnut-spread-contaminant-detection | -0.0638 | 0.0015 | -132.0 | yes, `gbt` |
| seismic-bumps | +0.0317 | 0.0104 | +9.6 | yes, `hcbr` |
| Bioresponse | -0.1487 | 0.0042 | -113.1 | yes, `gbt` |
| churn | -0.0940 | 0.0062 | -48.3 | yes, `gbt` |
| polish_companies_bankruptcy | -0.1116 | 0.0029 | -120.0 | yes, `gbt` |
| taiwanese_bankruptcy_prediction | -0.0390 | 0.0055 | -22.4 | yes, `gbt` |
| NATICUSdroid | -0.0125 | 0.0006 | -66.4 | yes, `gbt` |
| coil2000_insurance_policies | -0.0253 | 0.0065 | -12.3 | yes, `gbt` |
| Bank_Customer_Churn | -0.0742 | 0.0074 | -31.7 | yes, `gbt` |
| heloc | -0.0235 | 0.0022 | -33.3 | yes, `gbt` |
| jm1 | -0.0686 | 0.0050 | -43.6 | yes, `gbt` |
| E-CommereShippingData | -0.0077 | 0.0034 | -7.1 | no |
| online_shoppers_intention | -0.0788 | 0.0055 | -45.2 | yes, `gbt` |
| in_vehicle_coupon_recommendation | -0.1531 | 0.0043 | -111.9 | yes, `gbt` |
| HR_Analytics_Job_Change_of_Data_Scientists | -0.1074 | 0.0056 | -61.1 | yes, `gbt` |
| credit_card_clients_default | -0.0770 | 0.0055 | -44.2 | yes, `gbt` |
| Amazon_employee_access | -0.0950 | 0.0042 | -72.1 | yes, `gbt` |
| bank-marketing | -0.0877 | 0.0042 | -66.1 | yes, `gbt` |
| kddcup09_appetency | +0.0102 | 0.0032 | +10.0 | yes, `hcbr` |
| Diabetes130US | -0.0170 | 0.0027 | -19.8 | yes, `gbt` |
| APSFailure | -0.0188 | 0.0005 | -113.7 | yes, `gbt` |
| customer_satisfaction_in_airline | -0.0458 | 0.0022 | -64.4 | yes, `gbt` |
| GiveMeSomeCredit | -0.0720 | 0.0029 | -77.3 | yes, `gbt` |

### `hcbr` - `rf` on each dataset, AUC

| dataset | mean | sigma | z | resolved |
| --- | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | -0.0139 | 0.0233 | -1.9 | no |
| diabetes | -0.0339 | 0.0106 | -10.1 | yes, `rf` |
| credit-g | -0.0203 | 0.0069 | -9.4 | yes, `rf` |
| qsar-biodeg | -0.0404 | 0.0019 | -67.2 | yes, `rf` |
| Fitness_Club | -0.0028 | 0.0097 | -0.9 | no |
| Is-this-a-good-customer | -0.0362 | 0.0110 | -10.5 | yes, `rf` |
| Marketing_Campaign | -0.0356 | 0.0087 | -13.0 | yes, `rf` |
| hazelnut-spread-contaminant-detection | -0.0480 | 0.0013 | -112.9 | yes, `rf` |
| seismic-bumps | +0.0151 | 0.0118 | +4.0 | yes, `hcbr` |
| Bioresponse | -0.1522 | 0.0033 | -144.7 | yes, `rf` |
| churn | -0.0908 | 0.0073 | -39.2 | yes, `rf` |
| polish_companies_bankruptcy | -0.0579 | 0.0049 | -37.3 | yes, `rf` |
| taiwanese_bankruptcy_prediction | -0.0337 | 0.0056 | -19.0 | yes, `rf` |
| NATICUSdroid | -0.0047 | 0.0008 | -17.9 | no |
| coil2000_insurance_policies | +0.0104 | 0.0068 | +4.8 | yes, `hcbr` |
| Bank_Customer_Churn | -0.0694 | 0.0079 | -27.8 | yes, `rf` |
| heloc | -0.0270 | 0.0027 | -31.5 | yes, `rf` |
| jm1 | -0.0795 | 0.0039 | -63.8 | yes, `rf` |
| E-CommereShippingData | -0.0081 | 0.0028 | -9.2 | no |
| online_shoppers_intention | -0.0755 | 0.0048 | -50.1 | yes, `rf` |
| in_vehicle_coupon_recommendation | -0.1394 | 0.0045 | -98.7 | yes, `rf` |
| HR_Analytics_Job_Change_of_Data_Scientists | -0.0985 | 0.0060 | -52.1 | yes, `rf` |
| credit_card_clients_default | -0.0636 | 0.0059 | -33.9 | yes, `rf` |
| Amazon_employee_access | -0.0832 | 0.0066 | -39.7 | yes, `rf` |
| bank-marketing | -0.0561 | 0.0041 | -43.0 | yes, `rf` |
| kddcup09_appetency | +0.0445 | 0.0067 | +20.9 | yes, `hcbr` |
| Diabetes130US | -0.0183 | 0.0029 | -20.2 | yes, `rf` |
| APSFailure | -0.0179 | 0.0007 | -77.4 | yes, `rf` |
| customer_satisfaction_in_airline | -0.0457 | 0.0022 | -64.9 | yes, `rf` |
| GiveMeSomeCredit | -0.0531 | 0.0028 | -59.7 | yes, `rf` |

### `hcbr` - `lr_raw` on each dataset, AUC

| dataset | mean | sigma | z | resolved |
| --- | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | -0.0853 | 0.0166 | -16.2 | yes, `lr_raw` |
| diabetes | -0.0404 | 0.0101 | -12.6 | yes, `lr_raw` |
| credit-g | -0.0256 | 0.0070 | -11.5 | yes, `lr_raw` |
| qsar-biodeg | -0.0323 | 0.0061 | -16.9 | yes, `lr_raw` |
| Fitness_Club | -0.0361 | 0.0075 | -15.1 | yes, `lr_raw` |
| Is-this-a-good-customer | -0.0443 | 0.0084 | -16.8 | yes, `lr_raw` |
| Marketing_Campaign | -0.0383 | 0.0049 | -24.5 | yes, `lr_raw` |
| hazelnut-spread-contaminant-detection | -0.0428 | 0.0015 | -88.4 | yes, `lr_raw` |
| seismic-bumps | -0.0132 | 0.0123 | -3.4 | yes, `lr_raw` |
| Bioresponse | -0.1170 | 0.0025 | -145.2 | yes, `lr_raw` |
| churn | +0.0018 | 0.0054 | +1.0 | no |
| polish_companies_bankruptcy | -0.0291 | 0.0092 | -10.0 | yes, `lr_raw` |
| taiwanese_bankruptcy_prediction | -0.0165 | 0.0098 | -5.3 | yes, `lr_raw` |
| NATICUSdroid | -0.0085 | 0.0005 | -54.9 | no |
| coil2000_insurance_policies | -0.0278 | 0.0053 | -16.7 | yes, `lr_raw` |
| Bank_Customer_Churn | +0.0158 | 0.0074 | +6.8 | yes, `hcbr` |
| heloc | -0.0174 | 0.0025 | -22.4 | yes, `lr_raw` |
| jm1 | -0.0435 | 0.0040 | -34.7 | yes, `lr_raw` |
| E-CommereShippingData | +0.0031 | 0.0023 | +4.3 | no |
| online_shoppers_intention | -0.0472 | 0.0056 | -26.9 | yes, `lr_raw` |
| in_vehicle_coupon_recommendation | -0.0676 | 0.0039 | -54.1 | yes, `lr_raw` |
| HR_Analytics_Job_Change_of_Data_Scientists | -0.1083 | 0.0052 | -65.8 | yes, `lr_raw` |
| credit_card_clients_default | -0.0222 | 0.0055 | -12.7 | yes, `lr_raw` |
| Amazon_employee_access | -0.0766 | 0.0034 | -71.4 | yes, `lr_raw` |
| bank-marketing | -0.0756 | 0.0037 | -65.4 | yes, `lr_raw` |
| kddcup09_appetency | -0.0417 | 0.0044 | -29.6 | yes, `lr_raw` |
| Diabetes130US | -0.0463 | 0.0021 | -68.6 | yes, `lr_raw` |
| APSFailure | -0.0132 | 0.0011 | -38.5 | yes, `lr_raw` |
| customer_satisfaction_in_airline | -0.0176 | 0.0022 | -24.8 | yes, `lr_raw` |
| GiveMeSomeCredit | +0.0930 | 0.0030 | +97.6 | yes, `hcbr` |

### `hcbr` - `lr` on each dataset, AUC

| dataset | mean | sigma | z | resolved |
| --- | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | -0.0510 | 0.0249 | -6.5 | yes, `lr` |
| diabetes | -0.0135 | 0.0069 | -6.2 | yes, `lr` |
| credit-g | -0.0199 | 0.0060 | -10.5 | yes, `lr` |
| qsar-biodeg | -0.0259 | 0.0034 | -24.3 | yes, `lr` |
| Fitness_Club | -0.0213 | 0.0071 | -9.5 | yes, `lr` |
| Is-this-a-good-customer | -0.0363 | 0.0094 | -12.1 | yes, `lr` |
| Marketing_Campaign | -0.0298 | 0.0053 | -17.7 | yes, `lr` |
| hazelnut-spread-contaminant-detection | -0.0198 | 0.0018 | -34.5 | yes, `lr` |
| seismic-bumps | -0.0131 | 0.0061 | -6.8 | yes, `lr` |
| Bioresponse | -0.1318 | 0.0031 | -132.7 | yes, `lr` |
| churn | -0.0401 | 0.0057 | -22.1 | yes, `lr` |
| polish_companies_bankruptcy | -0.0120 | 0.0049 | -7.7 | yes, `lr` |
| taiwanese_bankruptcy_prediction | -0.0330 | 0.0031 | -33.5 | yes, `lr` |
| NATICUSdroid | -0.0085 | 0.0005 | -54.9 | no |
| coil2000_insurance_policies | -0.0347 | 0.0037 | -29.3 | yes, `lr` |
| Bank_Customer_Churn | -0.0601 | 0.0076 | -25.1 | yes, `lr` |
| heloc | -0.0305 | 0.0023 | -42.2 | yes, `lr` |
| jm1 | -0.0449 | 0.0048 | -29.8 | yes, `lr` |
| E-CommereShippingData | -0.0085 | 0.0023 | -11.5 | no |
| online_shoppers_intention | -0.0531 | 0.0051 | -32.8 | yes, `lr` |
| in_vehicle_coupon_recommendation | -0.0694 | 0.0039 | -56.5 | yes, `lr` |
| HR_Analytics_Job_Change_of_Data_Scientists | -0.1076 | 0.0051 | -66.3 | yes, `lr` |
| credit_card_clients_default | -0.0720 | 0.0058 | -39.0 | yes, `lr` |
| Amazon_employee_access | -0.0997 | 0.0042 | -75.1 | yes, `lr` |
| bank-marketing | -0.0839 | 0.0032 | -82.0 | yes, `lr` |
| kddcup09_appetency | -0.0447 | 0.0026 | -55.0 | yes, `lr` |
| Diabetes130US | -0.0452 | 0.0020 | -71.3 | yes, `lr` |
| APSFailure | -0.0153 | 0.0005 | -90.7 | yes, `lr` |
| customer_satisfaction_in_airline | -0.0183 | 0.0023 | -25.5 | yes, `lr` |
| GiveMeSomeCredit | -0.0530 | 0.0032 | -52.6 | yes, `lr` |

### `hcbr` - `nb` on each dataset, AUC

| dataset | mean | sigma | z | resolved |
| --- | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | -0.0322 | 0.0235 | -4.3 | yes, `nb` |
| diabetes | -0.0231 | 0.0071 | -10.3 | yes, `nb` |
| credit-g | -0.0228 | 0.0078 | -9.2 | yes, `nb` |
| qsar-biodeg | -0.0052 | 0.0028 | -5.9 | no |
| Fitness_Club | -0.0160 | 0.0070 | -7.2 | yes, `nb` |
| Is-this-a-good-customer | -0.0305 | 0.0095 | -10.1 | yes, `nb` |
| Marketing_Campaign | +0.0431 | 0.0058 | +23.6 | yes, `hcbr` |
| hazelnut-spread-contaminant-detection | +0.0182 | 0.0011 | +52.4 | yes, `hcbr` |
| seismic-bumps | -0.0155 | 0.0098 | -5.0 | yes, `nb` |
| Bioresponse | -0.0034 | 0.0009 | -12.0 | no |
| churn | -0.0147 | 0.0052 | -8.9 | yes, `nb` |
| polish_companies_bankruptcy | +0.0034 | 0.0024 | +4.4 | no |
| taiwanese_bankruptcy_prediction | -0.0283 | 0.0039 | -22.7 | yes, `nb` |
| NATICUSdroid | +0.0006 | 0.0003 | +7.5 | no |
| coil2000_insurance_policies | -0.0154 | 0.0038 | -12.8 | yes, `nb` |
| Bank_Customer_Churn | -0.0495 | 0.0074 | -21.2 | yes, `nb` |
| heloc | -0.0053 | 0.0026 | -6.5 | no |
| jm1 | -0.0299 | 0.0041 | -22.9 | yes, `nb` |
| E-CommereShippingData | -0.0054 | 0.0020 | -8.5 | no |
| online_shoppers_intention | -0.0175 | 0.0054 | -10.4 | yes, `nb` |
| in_vehicle_coupon_recommendation | -0.0319 | 0.0040 | -25.4 | yes, `nb` |
| HR_Analytics_Job_Change_of_Data_Scientists | -0.0895 | 0.0054 | -52.6 | yes, `nb` |
| credit_card_clients_default | -0.0486 | 0.0056 | -27.6 | yes, `nb` |
| Amazon_employee_access | -0.0352 | 0.0036 | -30.6 | yes, `nb` |
| bank-marketing | -0.0601 | 0.0035 | -54.3 | yes, `nb` |
| kddcup09_appetency | +0.0859 | 0.0032 | +85.0 | yes, `hcbr` |
| Diabetes130US | -0.0341 | 0.0025 | -44.0 | yes, `nb` |
| APSFailure | -0.0007 | 0.0003 | -8.2 | no |
| customer_satisfaction_in_airline | +0.0096 | 0.0022 | +13.5 | no |
| GiveMeSomeCredit | -0.0487 | 0.0030 | -50.9 | yes, `nb` |

### `hcbr` - `hcbr_0` on each dataset, AUC

| dataset | mean | sigma | z | resolved |
| --- | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | -0.0239 | 0.0272 | -2.8 | no |
| diabetes | +0.0343 | 0.0105 | +10.3 | yes, `hcbr` |
| credit-g | +0.0158 | 0.0044 | +11.4 | yes, `hcbr` |
| qsar-biodeg | +0.0420 | 0.0018 | +73.1 | yes, `hcbr` |
| Fitness_Club | +0.1252 | 0.0150 | +26.5 | yes, `hcbr` |
| Is-this-a-good-customer | -0.0076 | 0.0090 | -2.6 | no |
| Marketing_Campaign | +0.0878 | 0.0058 | +48.0 | yes, `hcbr` |
| hazelnut-spread-contaminant-detection | +0.0125 | 0.0007 | +55.3 | yes, `hcbr` |
| seismic-bumps | -0.0084 | 0.0116 | -2.3 | no |
| Bioresponse | +0.0094 | 0.0003 | +87.6 | no |
| churn | +0.0312 | 0.0054 | +18.3 | yes, `hcbr` |
| polish_companies_bankruptcy | +0.0232 | 0.0027 | +27.7 | yes, `hcbr` |
| taiwanese_bankruptcy_prediction | -0.0232 | 0.0031 | -23.5 | yes, `hcbr_0` |
| NATICUSdroid | +0.0144 | 0.0003 | +159.6 | yes, `hcbr` |
| coil2000_insurance_policies | +0.0050 | 0.0036 | +4.5 | no |
| Bank_Customer_Churn | +0.0390 | 0.0076 | +16.3 | yes, `hcbr` |
| heloc | +0.0663 | 0.0035 | +59.6 | yes, `hcbr` |
| jm1 | -0.0140 | 0.0056 | -8.0 | yes, `hcbr_0` |
| E-CommereShippingData | +0.0807 | 0.0043 | +59.2 | yes, `hcbr` |
| online_shoppers_intention | -0.0257 | 0.0053 | -15.2 | yes, `hcbr_0` |
| in_vehicle_coupon_recommendation | +0.0113 | 0.0045 | +7.9 | yes, `hcbr` |
| HR_Analytics_Job_Change_of_Data_Scientists | -0.0237 | 0.0054 | -13.8 | yes, `hcbr_0` |
| credit_card_clients_default | -0.0029 | 0.0056 | -1.6 | no |
| Amazon_employee_access | +0.1276 | 0.0037 | +108.4 | yes, `hcbr` |
| bank-marketing | -0.0426 | 0.0036 | -37.1 | yes, `hcbr_0` |
| kddcup09_appetency | +0.0476 | 0.0071 | +21.2 | yes, `hcbr` |
| Diabetes130US | -0.0005 | 0.0026 | -0.6 | no |
| APSFailure | +0.0891 | 0.0008 | +358.5 | yes, `hcbr` |
| customer_satisfaction_in_airline | +0.0469 | 0.0022 | +66.7 | yes, `hcbr` |
| GiveMeSomeCredit | +0.0085 | 0.0034 | +7.9 | no |

### `hcbr` - `hcbr_raw` on each dataset, AUC

| dataset | mean | sigma | z | resolved |
| --- | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | +0.0210 | 0.0194 | +3.4 | yes, `hcbr` |
| diabetes | +0.1301 | 0.0147 | +28.0 | yes, `hcbr` |
| credit-g | +0.0116 | 0.0037 | +9.8 | yes, `hcbr` |
| qsar-biodeg | +0.0083 | 0.0021 | +12.6 | no |
| Fitness_Club | +0.0143 | 0.0092 | +4.9 | yes, `hcbr` |
| Is-this-a-good-customer | +0.0065 | 0.0128 | +1.6 | no |
| Marketing_Campaign | +0.0204 | 0.0026 | +24.8 | yes, `hcbr` |
| hazelnut-spread-contaminant-detection | +0.2230 | 0.0059 | +120.3 | yes, `hcbr` |
| seismic-bumps | +0.0238 | 0.0116 | +6.5 | yes, `hcbr` |
| Bioresponse | -0.0064 | 0.0007 | -29.7 | no |
| churn | +0.1144 | 0.0073 | +49.4 | yes, `hcbr` |
| polish_companies_bankruptcy | +0.1979 | 0.0126 | +49.8 | yes, `hcbr` |
| taiwanese_bankruptcy_prediction | +0.1654 | 0.0154 | +33.9 | yes, `hcbr` |
| NATICUSdroid | +0.0000 | 0.0000 | +0.0 | no |
| coil2000_insurance_policies | +0.0000 | 0.0000 | +0.0 | no |
| Bank_Customer_Churn | -0.0069 | 0.0054 | -4.0 | no |
| heloc | +0.0043 | 0.0029 | +4.8 | no |
| jm1 | -0.0079 | 0.0037 | -6.7 | no |
| E-CommereShippingData | +0.0302 | 0.0042 | +22.9 | yes, `hcbr` |
| online_shoppers_intention | +0.0081 | 0.0064 | +4.0 | no |
| in_vehicle_coupon_recommendation | +0.0000 | 0.0000 | +0.0 | no |
| HR_Analytics_Job_Change_of_Data_Scientists | +0.0272 | 0.0061 | +14.1 | yes, `hcbr` |
| credit_card_clients_default | +0.0221 | 0.0051 | +13.8 | yes, `hcbr` |
| Amazon_employee_access | +0.0000 | 0.0000 | +0.0 | no |
| bank-marketing | -0.0071 | 0.0044 | -5.1 | no |
| kddcup09_appetency | +0.0047 | 0.0012 | +12.1 | no |
| Diabetes130US | +0.0034 | 0.0015 | +7.4 | no |
| APSFailure | +0.0129 | 0.0007 | +55.7 | yes, `hcbr` |
| customer_satisfaction_in_airline | +0.0185 | 0.0033 | +17.9 | yes, `hcbr` |
| GiveMeSomeCredit | +0.0916 | 0.0066 | +44.1 | yes, `hcbr` |

### `hcbr_cut` - `hcbr` on each dataset, MCC

| dataset | mean | sigma | z | resolved |
| --- | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | +0.0034 | 0.0337 | +0.3 | no |
| diabetes | -0.0063 | 0.0219 | -0.9 | no |
| credit-g | -0.0031 | 0.0327 | -0.3 | no |
| qsar-biodeg | -0.0038 | 0.0207 | -0.6 | no |
| Fitness_Club | -0.0153 | 0.0214 | -2.3 | no |
| Is-this-a-good-customer | -0.0116 | 0.0269 | -1.4 | no |
| Marketing_Campaign | -0.0015 | 0.0200 | -0.2 | no |
| hazelnut-spread-contaminant-detection | -0.0002 | 0.0086 | -0.1 | no |
| seismic-bumps | -0.0034 | 0.0252 | -0.4 | no |
| Bioresponse | +0.0237 | 0.0128 | +5.8 | yes, `hcbr_cut` |
| churn | +0.0070 | 0.0184 | +1.2 | no |
| polish_companies_bankruptcy | -0.0123 | 0.0097 | -4.0 | yes, `hcbr` |
| taiwanese_bankruptcy_prediction | -0.0102 | 0.0197 | -1.6 | no |
| NATICUSdroid | +0.0076 | 0.0096 | +2.5 | no |
| coil2000_insurance_policies | +0.0117 | 0.0211 | +1.8 | no |
| Bank_Customer_Churn | -0.0078 | 0.0082 | -3.0 | no |
| heloc | -0.0033 | 0.0044 | -2.4 | no |
| jm1 | +0.0319 | 0.0177 | +5.7 | yes, `hcbr_cut` |
| E-CommereShippingData | +0.1783 | 0.0202 | +27.9 | yes, `hcbr_cut` |
| online_shoppers_intention | +0.0013 | 0.0050 | +0.8 | no |
| in_vehicle_coupon_recommendation | -0.0049 | 0.0041 | -3.8 | no |
| HR_Analytics_Job_Change_of_Data_Scientists | +0.0040 | 0.0112 | +1.1 | no |
| credit_card_clients_default | -0.0041 | 0.0065 | -2.0 | no |
| Amazon_employee_access | +0.0036 | 0.0065 | +1.7 | no |
| bank-marketing | -0.0455 | 0.0483 | -3.0 | no |
| kddcup09_appetency | +0.0377 | 0.0113 | +10.5 | yes, `hcbr_cut` |
| Diabetes130US | +0.0105 | 0.0036 | +9.2 | yes, `hcbr_cut` |
| APSFailure | +0.0019 | 0.0077 | +0.8 | no |
| customer_satisfaction_in_airline | -0.0330 | 0.0418 | -2.5 | no |
| GiveMeSomeCredit | -0.0009 | 0.0033 | -0.9 | no |

### `hcbr_cut` - `gbt_cut` on each dataset, MCC

| dataset | mean | sigma | z | resolved |
| --- | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | -0.0460 | 0.0308 | -4.7 | yes, `gbt_cut` |
| diabetes | -0.0354 | 0.0321 | -3.5 | yes, `gbt_cut` |
| credit-g | -0.0107 | 0.0144 | -2.3 | no |
| qsar-biodeg | -0.0988 | 0.0190 | -16.5 | yes, `gbt_cut` |
| Fitness_Club | -0.0046 | 0.0211 | -0.7 | no |
| Is-this-a-good-customer | -0.0376 | 0.0239 | -5.0 | yes, `gbt_cut` |
| Marketing_Campaign | -0.0876 | 0.0191 | -14.5 | yes, `gbt_cut` |
| hazelnut-spread-contaminant-detection | -0.1593 | 0.0069 | -73.1 | yes, `gbt_cut` |
| seismic-bumps | +0.0528 | 0.0212 | +7.9 | yes, `hcbr_cut` |
| Bioresponse | -0.2678 | 0.0154 | -54.9 | yes, `gbt_cut` |
| churn | -0.4062 | 0.0195 | -65.8 | yes, `gbt_cut` |
| polish_companies_bankruptcy | -0.3151 | 0.0139 | -71.5 | yes, `gbt_cut` |
| taiwanese_bankruptcy_prediction | -0.1133 | 0.0272 | -13.2 | yes, `gbt_cut` |
| NATICUSdroid | -0.0511 | 0.0051 | -31.5 | yes, `gbt_cut` |
| coil2000_insurance_policies | -0.0189 | 0.0108 | -5.6 | yes, `gbt_cut` |
| Bank_Customer_Churn | -0.1413 | 0.0132 | -33.8 | yes, `gbt_cut` |
| heloc | -0.0465 | 0.0067 | -22.1 | yes, `gbt_cut` |
| jm1 | -0.0741 | 0.0072 | -32.4 | yes, `gbt_cut` |
| E-CommereShippingData | -0.0675 | 0.0040 | -54.0 | yes, `gbt_cut` |
| online_shoppers_intention | -0.1441 | 0.0177 | -25.8 | yes, `gbt_cut` |
| in_vehicle_coupon_recommendation | -0.2328 | 0.0078 | -94.4 | yes, `gbt_cut` |
| HR_Analytics_Job_Change_of_Data_Scientists | -0.2027 | 0.0218 | -29.5 | yes, `gbt_cut` |
| credit_card_clients_default | -0.1502 | 0.0101 | -47.0 | yes, `gbt_cut` |
| Amazon_employee_access | -0.1917 | 0.0052 | -116.7 | yes, `gbt_cut` |
| bank-marketing | -0.1643 | 0.0526 | -9.9 | yes, `gbt_cut` |
| kddcup09_appetency | +0.0036 | 0.0044 | +2.6 | no |
| Diabetes130US | -0.0230 | 0.0043 | -16.9 | yes, `gbt_cut` |
| APSFailure | -0.3231 | 0.0049 | -210.2 | yes, `gbt_cut` |
| customer_satisfaction_in_airline | -0.1936 | 0.0456 | -13.4 | yes, `gbt_cut` |
| GiveMeSomeCredit | -0.1241 | 0.0088 | -44.5 | yes, `gbt_cut` |

### `hcbr_cut` - `lr_cut` on each dataset, MCC

| dataset | mean | sigma | z | resolved |
| --- | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | -0.0742 | 0.0467 | -5.0 | yes, `lr_cut` |
| diabetes | -0.0260 | 0.0216 | -3.8 | yes, `lr_cut` |
| credit-g | -0.0328 | 0.0272 | -3.8 | yes, `lr_cut` |
| qsar-biodeg | -0.0806 | 0.0181 | -14.0 | yes, `lr_cut` |
| Fitness_Club | -0.0529 | 0.0250 | -6.7 | yes, `lr_cut` |
| Is-this-a-good-customer | -0.0515 | 0.0247 | -6.6 | yes, `lr_cut` |
| Marketing_Campaign | -0.0593 | 0.0227 | -8.3 | yes, `lr_cut` |
| hazelnut-spread-contaminant-detection | -0.0354 | 0.0118 | -9.5 | yes, `lr_cut` |
| seismic-bumps | -0.0209 | 0.0246 | -2.7 | no |
| Bioresponse | -0.2282 | 0.0158 | -45.5 | yes, `lr_cut` |
| churn | -0.0937 | 0.0229 | -13.0 | yes, `lr_cut` |
| polish_companies_bankruptcy | -0.0332 | 0.0214 | -4.9 | yes, `lr_cut` |
| taiwanese_bankruptcy_prediction | -0.0781 | 0.0205 | -12.0 | yes, `lr_cut` |
| NATICUSdroid | -0.0347 | 0.0029 | -38.5 | yes, `lr_cut` |
| coil2000_insurance_policies | -0.0377 | 0.0094 | -12.6 | yes, `lr_cut` |
| Bank_Customer_Churn | -0.1117 | 0.0174 | -20.3 | yes, `lr_cut` |
| heloc | -0.0578 | 0.0067 | -27.5 | yes, `lr_cut` |
| jm1 | -0.0413 | 0.0093 | -14.0 | yes, `lr_cut` |
| E-CommereShippingData | -0.0520 | 0.0033 | -49.5 | yes, `lr_cut` |
| online_shoppers_intention | -0.1250 | 0.0167 | -23.7 | yes, `lr_cut` |
| in_vehicle_coupon_recommendation | -0.1028 | 0.0077 | -41.9 | yes, `lr_cut` |
| HR_Analytics_Job_Change_of_Data_Scientists | -0.2067 | 0.0205 | -31.9 | yes, `lr_cut` |
| credit_card_clients_default | -0.1512 | 0.0109 | -43.8 | yes, `lr_cut` |
| Amazon_employee_access | -0.1615 | 0.0070 | -72.5 | yes, `lr_cut` |
| bank-marketing | -0.1465 | 0.0508 | -9.1 | yes, `lr_cut` |
| kddcup09_appetency | -0.0265 | 0.0074 | -11.3 | yes, `lr_cut` |
| Diabetes130US | -0.0520 | 0.0043 | -37.9 | yes, `lr_cut` |
| APSFailure | -0.2213 | 0.0128 | -54.7 | yes, `lr_cut` |
| customer_satisfaction_in_airline | -0.0934 | 0.0458 | -6.5 | yes, `lr_cut` |
| GiveMeSomeCredit | -0.0725 | 0.0087 | -26.4 | yes, `lr_cut` |

### `hcbr_cut` - `nb_cut` on each dataset, MCC

| dataset | mean | sigma | z | resolved |
| --- | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | -0.0400 | 0.0581 | -2.2 | no |
| diabetes | -0.0432 | 0.0204 | -6.7 | yes, `nb_cut` |
| credit-g | -0.0548 | 0.0291 | -6.0 | yes, `nb_cut` |
| qsar-biodeg | -0.0076 | 0.0180 | -1.3 | no |
| Fitness_Club | -0.0347 | 0.0270 | -4.1 | yes, `nb_cut` |
| Is-this-a-good-customer | -0.0518 | 0.0215 | -7.6 | yes, `nb_cut` |
| Marketing_Campaign | +0.0504 | 0.0216 | +7.4 | yes, `hcbr_cut` |
| hazelnut-spread-contaminant-detection | +0.0356 | 0.0077 | +14.7 | yes, `hcbr_cut` |
| seismic-bumps | -0.0302 | 0.0182 | -5.2 | yes, `nb_cut` |
| Bioresponse | -0.0220 | 0.0130 | -5.3 | yes, `nb_cut` |
| churn | -0.0500 | 0.0238 | -6.6 | yes, `nb_cut` |
| polish_companies_bankruptcy | +0.0090 | 0.0222 | +1.3 | no |
| taiwanese_bankruptcy_prediction | -0.0516 | 0.0149 | -11.0 | yes, `nb_cut` |
| NATICUSdroid | -0.0194 | 0.0032 | -19.1 | yes, `nb_cut` |
| coil2000_insurance_policies | -0.0151 | 0.0137 | -3.5 | yes, `nb_cut` |
| Bank_Customer_Churn | -0.0777 | 0.0156 | -15.7 | yes, `nb_cut` |
| heloc | -0.0239 | 0.0056 | -13.6 | yes, `nb_cut` |
| jm1 | -0.0292 | 0.0078 | -11.9 | yes, `nb_cut` |
| E-CommereShippingData | -0.0441 | 0.0039 | -35.9 | yes, `nb_cut` |
| online_shoppers_intention | -0.0235 | 0.0160 | -4.6 | yes, `nb_cut` |
| in_vehicle_coupon_recommendation | -0.0393 | 0.0081 | -15.3 | yes, `nb_cut` |
| HR_Analytics_Job_Change_of_Data_Scientists | -0.1359 | 0.0205 | -20.9 | yes, `nb_cut` |
| credit_card_clients_default | -0.0939 | 0.0107 | -27.8 | yes, `nb_cut` |
| Amazon_employee_access | +0.0346 | 0.0079 | +13.8 | yes, `hcbr_cut` |
| bank-marketing | -0.1131 | 0.0506 | -7.1 | yes, `nb_cut` |
| kddcup09_appetency | +0.0750 | 0.0034 | +69.3 | yes, `hcbr_cut` |
| Diabetes130US | -0.0281 | 0.0027 | -33.2 | yes, `nb_cut` |
| APSFailure | +0.0162 | 0.0039 | +13.2 | yes, `hcbr_cut` |
| customer_satisfaction_in_airline | -0.0104 | 0.0459 | -0.7 | no |
| GiveMeSomeCredit | -0.0692 | 0.0077 | -28.6 | yes, `nb_cut` |

### Share of the cases answered class 1

Mean over the decision repetitions and their folds, next to the share of class 1. A cut that is misplaced shows here: it is chosen on fits on nine tenths of the training rows and applied to a fit on all of them, whose scores can be on another scale.

| dataset | class 1 | `hcbr` | `hcbr_cut` | `nb` | `nb_cut` | `lr` | `lr_cut` | `gbt` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | 0.238 | 0.324 | 0.433 | 0.219 | 0.313 | 0.044 | 0.291 | 0.171 | 0.306 |
| diabetes | 0.349 | 0.346 | 0.421 | 0.367 | 0.383 | 0.098 | 0.378 | 0.322 | 0.420 |
| credit-g | 0.300 | 0.312 | 0.379 | 0.299 | 0.384 | 0.142 | 0.338 | 0.225 | 0.368 |
| qsar-biodeg | 0.337 | 0.337 | 0.310 | 0.409 | 0.324 | 0.302 | 0.308 | 0.320 | 0.335 |
| Fitness_Club | 0.303 | 0.289 | 0.392 | 0.270 | 0.292 | 0.218 | 0.288 | 0.253 | 0.302 |
| Is-this-a-good-customer | 0.114 | 0.111 | 0.297 | 0.099 | 0.302 | 0.001 | 0.313 | 0.040 | 0.261 |
| Marketing_Campaign | 0.149 | 0.151 | 0.120 | 0.176 | 0.106 | 0.065 | 0.162 | 0.092 | 0.179 |
| hazelnut-spread-contaminant-detection | 0.500 | 0.505 | 0.526 | 0.666 | 0.527 | 0.516 | 0.532 | 0.525 | 0.531 |
| seismic-bumps | 0.066 | 0.088 | 0.174 | 0.236 | 0.180 | 0.000 | 0.218 | 0.018 | 0.174 |
| Bioresponse | 0.458 | 0.446 | 0.583 | 0.504 | 0.450 | 0.441 | 0.459 | 0.444 | 0.455 |
| churn | 0.141 | 0.137 | 0.175 | 0.125 | 0.119 | 0.060 | 0.171 | 0.115 | 0.123 |
| polish_companies_bankruptcy | 0.069 | 0.081 | 0.075 | 0.183 | 0.110 | 0.020 | 0.092 | 0.047 | 0.054 |
| taiwanese_bankruptcy_prediction | 0.032 | 0.050 | 0.044 | 0.167 | 0.045 | 0.004 | 0.055 | 0.012 | 0.043 |
| NATICUSdroid | 0.350 | 0.349 | 0.360 | 0.395 | 0.357 | 0.353 | 0.352 | 0.348 | 0.345 |
| coil2000_insurance_policies | 0.060 | 0.073 | 0.177 | 0.200 | 0.128 | 0.000 | 0.173 | 0.013 | 0.287 |
| Bank_Customer_Churn | 0.204 | 0.201 | 0.194 | 0.188 | 0.185 | 0.117 | 0.180 | 0.137 | 0.146 |
| heloc | 0.478 | 0.448 | 0.427 | 0.457 | 0.412 | 0.439 | 0.432 | 0.437 | 0.415 |
| jm1 | 0.193 | 0.225 | 0.419 | 0.336 | 0.303 | 0.038 | 0.258 | 0.067 | 0.257 |
| E-CommereShippingData | 0.403 | 0.399 | 0.754 | 0.603 | 0.729 | 0.449 | 0.723 | 0.523 | 0.718 |
| online_shoppers_intention | 0.155 | 0.161 | 0.184 | 0.253 | 0.218 | 0.091 | 0.184 | 0.130 | 0.172 |
| in_vehicle_coupon_recommendation | 0.432 | 0.430 | 0.482 | 0.402 | 0.416 | 0.377 | 0.424 | 0.388 | 0.409 |
| HR_Analytics_Job_Change_of_Data_Scientists | 0.249 | 0.236 | 0.396 | 0.295 | 0.368 | 0.146 | 0.320 | 0.233 | 0.313 |
| credit_card_clients_default | 0.221 | 0.228 | 0.099 | 0.252 | 0.206 | 0.103 | 0.178 | 0.122 | 0.174 |
| Amazon_employee_access | 0.058 | 0.072 | 0.086 | 0.014 | 0.238 | 0.015 | 0.062 | 0.034 | 0.050 |
| bank-marketing | 0.117 | 0.125 | 0.055 | 0.155 | 0.045 | 0.028 | 0.091 | 0.034 | 0.093 |
| kddcup09_appetency | 0.018 | 0.015 | 0.222 | 0.000 | 0.826 | 0.000 | 0.144 | 0.001 | 0.107 |
| Diabetes130US | 0.088 | 0.089 | 0.374 | 0.046 | 0.336 | 0.000 | 0.142 | 0.003 | 0.124 |
| APSFailure | 0.018 | 0.019 | 0.025 | 0.085 | 0.034 | 0.014 | 0.018 | 0.016 | 0.017 |
| customer_satisfaction_in_airline | 0.453 | 0.457 | 0.491 | 0.454 | 0.471 | 0.460 | 0.460 | 0.463 | 0.469 |
| GiveMeSomeCredit | 0.067 | 0.144 | 0.143 | 0.081 | 0.087 | 0.016 | 0.092 | 0.022 | 0.086 |

### Where the cuts fell

For each arm with a cut: the share of the training rows above its cut, each row scored by a fit that did not see it; the share of the held-out rows it answers class 1; and the folds, of those of the decision repetitions, in which it answered one class only. When the first two differ widely the cut did not carry over to the fit on all the training rows, and the MCC of the arm on that dataset says so and little else. A cut is marked misplaced when the two shares differ by more than 0.01 and the larger is more than 1.5 times the smaller; or when the same holds of the shares below the cut and answered class 0; or when, in at least 10% of the folds, the arm answered one class only though the cut, had it carried over, left at least 5 rows of the fold on the other side.

|  | `hcbr_cut` | `nb_cut` | `lr_cut` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | 0.413 / 0.433 / 0 of 30 | 0.313 / 0.313 / 0 of 30 | 0.290 / 0.291 / 0 of 30 | 0.306 / 0.306 / 0 of 30 |
| diabetes | 0.411 / 0.421 / 0 of 30 | 0.378 / 0.383 / 0 of 30 | 0.371 / 0.378 / 0 of 30 | 0.416 / 0.420 / 0 of 30 |
| credit-g | 0.368 / 0.379 / 0 of 30 | 0.380 / 0.384 / 0 of 30 | 0.333 / 0.338 / 0 of 30 | 0.369 / 0.368 / 0 of 30 |
| qsar-biodeg | 0.305 / 0.310 / 0 of 30 | 0.323 / 0.324 / 0 of 30 | 0.307 / 0.308 / 0 of 30 | 0.334 / 0.335 / 0 of 30 |
| Fitness_Club | 0.370 / 0.392 / 0 of 30 | 0.295 / 0.292 / 0 of 30 | 0.288 / 0.288 / 0 of 30 | 0.301 / 0.302 / 0 of 30 |
| Is-this-a-good-customer | 0.260 / 0.297 / 0 of 30 | 0.298 / 0.302 / 0 of 30 | 0.312 / 0.313 / 0 of 30 | 0.249 / 0.261 / 0 of 30 |
| Marketing_Campaign | 0.122 / 0.120 / 0 of 30 | 0.102 / 0.106 / 0 of 30 | 0.162 / 0.162 / 0 of 30 | 0.178 / 0.179 / 0 of 30 |
| hazelnut-spread-contaminant-detection | 0.527 / 0.526 / 0 of 30 | 0.527 / 0.527 / 0 of 30 | 0.535 / 0.532 / 0 of 30 | 0.531 / 0.531 / 0 of 30 |
| seismic-bumps | 0.155 / 0.174 / 0 of 30 | 0.177 / 0.180 / 0 of 30 | 0.197 / 0.218 / 0 of 30 | 0.157 / 0.174 / 0 of 30 |
| Bioresponse | 0.582 / 0.583 / 0 of 30 | 0.451 / 0.450 / 0 of 30 | 0.460 / 0.459 / 0 of 30 | 0.455 / 0.455 / 0 of 30 |
| churn | 0.168 / 0.175 / 0 of 30 | 0.117 / 0.119 / 0 of 30 | 0.169 / 0.171 / 0 of 30 | 0.122 / 0.123 / 0 of 30 |
| polish_companies_bankruptcy | 0.080 / 0.075 / 0 of 30 | 0.110 / 0.110 / 0 of 30 | 0.092 / 0.092 / 0 of 30 | 0.054 / 0.054 / 0 of 30 |
| taiwanese_bankruptcy_prediction | 0.046 / 0.044 / 0 of 30 | 0.044 / 0.045 / 0 of 30 | 0.054 / 0.055 / 0 of 30 | 0.042 / 0.043 / 0 of 30 |
| NATICUSdroid | 0.360 / 0.360 / 0 of 30 | 0.357 / 0.357 / 0 of 30 | 0.351 / 0.352 / 0 of 30 | 0.344 / 0.345 / 0 of 30 |
| coil2000_insurance_policies | 0.166 / 0.177 / 0 of 30 | 0.126 / 0.128 / 0 of 30 | 0.171 / 0.173 / 0 of 30 | 0.270 / 0.287 / 0 of 30 |
| Bank_Customer_Churn | 0.195 / 0.194 / 0 of 30 | 0.185 / 0.185 / 0 of 30 | 0.179 / 0.180 / 0 of 30 | 0.145 / 0.146 / 0 of 30 |
| heloc | 0.433 / 0.427 / 0 of 30 | 0.412 / 0.412 / 0 of 30 | 0.431 / 0.432 / 0 of 30 | 0.415 / 0.415 / 0 of 30 |
| jm1 | 0.366 / 0.419 / 0 of 30 | 0.303 / 0.303 / 0 of 30 | 0.259 / 0.258 / 0 of 30 | 0.254 / 0.257 / 0 of 30 |
| E-CommereShippingData | 0.711 / 0.754 / 0 of 30 | 0.728 / 0.729 / 0 of 30 | 0.723 / 0.723 / 0 of 30 | 0.718 / 0.718 / 0 of 30 |
| online_shoppers_intention | 0.175 / 0.184 / 0 of 30 | 0.218 / 0.218 / 0 of 30 | 0.185 / 0.184 / 0 of 30 | 0.171 / 0.172 / 0 of 30 |
| in_vehicle_coupon_recommendation | 0.461 / 0.482 / 0 of 30 | 0.417 / 0.416 / 0 of 30 | 0.425 / 0.424 / 0 of 30 | 0.409 / 0.409 / 0 of 30 |
| HR_Analytics_Job_Change_of_Data_Scientists | 0.311 / 0.396 / 0 of 30 | 0.368 / 0.368 / 0 of 30 | 0.319 / 0.320 / 0 of 30 | 0.313 / 0.313 / 0 of 30 |
| credit_card_clients_default | 0.141 / 0.099 / 0 of 30 | 0.205 / 0.206 / 0 of 30 | 0.178 / 0.178 / 0 of 30 | 0.174 / 0.174 / 0 of 30 |
| Amazon_employee_access | 0.084 / 0.086 / 0 of 30 | 0.188 / 0.238 / 0 of 30 | 0.062 / 0.062 / 0 of 30 | 0.050 / 0.050 / 0 of 30 |
| bank-marketing | 0.099 / 0.055 / 1 of 30 **misplaced** | 0.045 / 0.045 / 0 of 30 | 0.091 / 0.091 / 0 of 30 | 0.093 / 0.093 / 0 of 30 |
| kddcup09_appetency | 0.183 / 0.222 / 0 of 30 | 0.369 / 0.826 / 0 of 30 **misplaced** | 0.142 / 0.144 / 0 of 30 | 0.100 / 0.107 / 0 of 30 |
| Diabetes130US | 0.286 / 0.374 / 0 of 30 | 0.330 / 0.336 / 0 of 30 | 0.142 / 0.142 / 0 of 30 | 0.124 / 0.124 / 0 of 30 |
| APSFailure | 0.025 / 0.025 / 0 of 30 | 0.034 / 0.034 / 0 of 30 | 0.018 / 0.018 / 0 of 30 | 0.017 / 0.017 / 0 of 30 |
| customer_satisfaction_in_airline | 0.464 / 0.491 / 0 of 30 | 0.471 / 0.471 / 0 of 30 | 0.460 / 0.460 / 0 of 30 | 0.469 / 0.469 / 0 of 30 |
| GiveMeSomeCredit | 0.134 / 0.143 / 0 of 30 | 0.087 / 0.087 / 0 of 30 | 0.092 / 0.092 / 0 of 30 | 0.086 / 0.086 / 0 of 30 |

### Penalties chosen on each dataset

| dataset | `lr` | `lr_raw` |
| --- | --- | --- |
| blood-transfusion-service-center | 10.0 (12), 1.0 (7), 100.0 (6), 0.1 (4), 0.01 (1) | 10.0 (23), 0.1 (3), 1.0 (2), 100.0 (2) |
| diabetes | 100.0 (16), 10.0 (14) | 10.0 (20), 1.0 (4), 0.01 (3), 100.0 (2), 0.1 (1) |
| credit-g | 10.0 (23), 100.0 (7) | 10.0 (29), 1.0 (1) |
| qsar-biodeg | 10.0 (30) | 1.0 (16), 10.0 (14) |
| Fitness_Club | 1.0 (25), 0.1 (3), 10.0 (2) | 10.0 (24), 1.0 (4), 0.1 (2) |
| Is-this-a-good-customer | 100.0 (19), 10.0 (9), 1000.0 (2) | 10.0 (25), 0.1 (2), 1.0 (2), 0.01 (1) |
| Marketing_Campaign | 10.0 (27), 1.0 (3) | 10.0 (17), 1.0 (13) |
| hazelnut-spread-contaminant-detection | 10.0 (29), 1.0 (1) | 1.0 (21), 0.1 (8), 0.01 (1) |
| seismic-bumps | 10000.0 (13), 100.0 (8), 1000.0 (6), 10.0 (3) | 10000.0 (14), 100.0 (9), 1000.0 (6), 10.0 (1) |
| Bioresponse | 100.0 (30) | 1000.0 (27), 100.0 (3) |
| churn | 10.0 (29), 1.0 (1) | 10.0 (29), 1.0 (1) |
| polish_companies_bankruptcy | 100.0 (18), 10.0 (12) | 0.1 (7), 1000.0 (6), 10000.0 (6), 0.01 (5), 1.0 (4), 10.0 (1), 100.0 (1) |
| taiwanese_bankruptcy_prediction | 100.0 (30) | 1000.0 (15), 10000.0 (8), 100.0 (7) |
| NATICUSdroid | 1.0 (13), 0.1 (8), 0.01 (6), 10.0 (3) | 1.0 (13), 0.1 (9), 0.01 (5), 10.0 (3) |
| coil2000_insurance_policies | 100.0 (30) | 100.0 (25), 10.0 (3), 1000.0 (2) |
| Bank_Customer_Churn | 10.0 (21), 1.0 (9) | 100.0 (27), 1000.0 (3) |
| heloc | 100.0 (29), 10.0 (1) | 1.0 (17), 0.1 (7), 10.0 (4), 0.01 (2) |
| jm1 | 10.0 (16), 100.0 (14) | 1.0 (14), 0.1 (7), 0.01 (5), 10.0 (4) |
| E-CommereShippingData | 10.0 (24), 100.0 (3), 0.1 (2), 1.0 (1) | 1000.0 (15), 10000.0 (15) |
| online_shoppers_intention | 100.0 (28), 10.0 (2) | 100.0 (30) |
| in_vehicle_coupon_recommendation | 10.0 (28), 1.0 (2) | 10.0 (29), 1.0 (1) |
| HR_Analytics_Job_Change_of_Data_Scientists | 10.0 (30) | 10.0 (30) |
| credit_card_clients_default | 100.0 (30) | 0.01 (13), 0.1 (9), 1.0 (8) |
| Amazon_employee_access | 1.0 (28), 0.1 (2) | 1.0 (17), 0.1 (13) |
| bank-marketing | 10.0 (30) | 10.0 (29), 0.01 (1) |
| kddcup09_appetency | 100.0 (27), 10.0 (3) | 100.0 (30) |
| Diabetes130US | 10.0 (30) | 10.0 (30) |
| APSFailure | 10.0 (28), 100.0 (2) | 1000.0 (27), 100.0 (3) |
| customer_satisfaction_in_airline | 0.01 (17), 0.1 (13) | 0.01 (21), 0.1 (9) |
| GiveMeSomeCredit | 10.0 (24), 100.0 (6) | 10.0 (30) |

### Settings chosen

- `hcbr_cv`: bins=4,epochs=0 (197), bins=16,epochs=1 (150), bins=4,epochs=5 (116), bins=4,epochs=1 (103), bins=16,epochs=5 (100), bins=64,epochs=5 (68), bins=16,epochs=0 (61), bins=64,epochs=1 (54), bins=64,epochs=0 (51)
- `lr`: alpha=10.0 (430), alpha=100.0 (303), alpha=1.0 (90), alpha=0.1 (32), alpha=0.01 (24), alpha=10000.0 (13), alpha=1000.0 (8)
- `lr_raw`: alpha=10.0 (345), alpha=100.0 (139), alpha=1.0 (138), alpha=1000.0 (101), alpha=0.1 (77), alpha=0.01 (57), alpha=10000.0 (43)

Fits that stopped at their iteration limit: none.

### The partition HCBR builds on each dataset

| dataset | cases | features | elements | elements of one feature | largest element |
| --- | ---: | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | 748 | 46 | 36 | 72.2% | 2 |
| diabetes | 768 | 110 | 110 | 100.0% | 1 |
| credit-g | 1000 | 111 | 111 | 100.0% | 1 |
| qsar-biodeg | 1054 | 446 | 438 | 98.6% | 4 |
| Fitness_Club | 1500 | 56 | 56 | 100.0% | 1 |
| Is-this-a-good-customer | 1723 | 111 | 111 | 100.0% | 1 |
| Marketing_Campaign | 2240 | 904 | 904 | 100.0% | 1 |
| hazelnut-spread-contaminant-detection | 2400 | 480 | 480 | 100.0% | 1 |
| seismic-bumps | 2584 | 118 | 118 | 100.0% | 1 |
| Bioresponse | 3751 | 8611 | 7487 | 97.0% | 81 |
| churn | 5000 | 273 | 226 | 79.2% | 2 |
| polish_companies_bankruptcy | 5910 | 1011 | 992 | 98.5% | 3 |
| taiwanese_bankruptcy_prediction | 6819 | 1459 | 1395 | 96.1% | 3 |
| NATICUSdroid | 7491 | 172 | 170 | 98.8% | 2 |
| coil2000_insurance_policies | 9822 | 649 | 613 | 94.5% | 3 |
| Bank_Customer_Churn | 10000 | 83 | 83 | 100.0% | 1 |
| heloc | 10459 | 249 | 232 | 99.6% | 18 |
| jm1 | 10885 | 250 | 234 | 93.2% | 2 |
| E-CommereShippingData | 10999 | 77 | 77 | 100.0% | 1 |
| online_shoppers_intention | 12330 | 157 | 156 | 99.4% | 2 |
| in_vehicle_coupon_recommendation | 12684 | 126 | 123 | 97.6% | 2 |
| HR_Analytics_Job_Change_of_Data_Scientists | 19158 | 219 | 218 | 99.5% | 2 |
| credit_card_clients_default | 30000 | 281 | 281 | 100.0% | 1 |
| Amazon_employee_access | 32769 | 15626 | 14506 | 93.3% | 6 |
| bank-marketing | 45211 | 76 | 76 | 100.0% | 1 |
| kddcup09_appetency | 50000 | 73063 | 41435 | 48.4% | 8 |
| Diabetes130US | 71518 | 2510 | 2502 | 99.7% | 3 |
| APSFailure | 76000 | 1810 | 1766 | 98.8% | 7 |
| customer_satisfaction_in_airline | 129880 | 137 | 135 | 98.5% | 2 |
| GiveMeSomeCredit | 150000 | 124 | 122 | 98.4% | 2 |

## Made-up problems

### Predictions

| prediction | statement | found | held |
| --- | --- | --- | --- |
| S1 | on `xor`, `hcbr`, `nb` and `lr` stay within 0.1 of an MCC of 0 in both encodings, and `gbt` is above 0.9 | largest of the three in absolute value 0.0025; `gbt` at least 0.9860 | yes |
| S2 | on `cut` with sets, at t = -3 and at t = 3, `hcbr_cut` is resolved above `hcbr` | -0.0002 (not resolved); +0.0110 (not resolved) | no |
| S3 | on `cut`, at t = -3 and at t = 3, `hcbr` on the table encoding is resolved above `hcbr` on sets | +0.0904 (resolved); +0.1493 (resolved) | yes |
| S4 | on `copies`, writing a feature that decides nothing 100 times lowers `hcbr` by a resolved 0.05 or more, and moves `lr` by less than 0.02 | `hcbr` +0.0049 (not resolved); `lr` -0.0003 | no |
| S5 | on `order`, `hcbr` is a resolved 0.05 or more lower with class 0 first, and with class 1 first, than with the cases as drawn | -0.0464 (resolved); -0.0613 (resolved) | no |
| S6 | on `label_noise` with 30 % of the training labels flipped, `hcbr_0` is resolved above `hcbr` | +0.4259 (resolved) | yes |

### `cut`, MCC

| condition | class 1 | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `nb` | `nb_cut` | `lr` | `lr_cut` | `gbt` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| t=-3,encoding=set | 0.890 | 0.7112 | 0.3260 | 0.7135 | 0.7501 | 0.7109 | 0.5092 | 0.6526 | 0.6952 | 0.8542 | 0.6025 | 0.7083 |
| t=-3,encoding=table | 0.890 | 0.8015 | 0.3775 | 0.8509 | 0.8039 | 0.8105 | 0.6482 | 0.6539 | 0.8998 | 0.9047 | 0.6025 | 0.7068 |
| t=-1,encoding=set | 0.597 | 0.9844 | 0.8037 | 0.9910 | 0.9907 | 0.9862 | 0.7595 | 0.7700 | 0.9991 | 0.9990 | 0.8079 | 0.8092 |
| t=-1,encoding=table | 0.597 | 0.9135 | 0.8240 | 0.9445 | 0.9104 | 0.9237 | 0.7700 | 0.7701 | 0.9990 | 0.9990 | 0.8079 | 0.8092 |
| t=0,encoding=set | 0.405 | 0.9886 | 0.8193 | 0.9944 | 0.9905 | 0.9862 | 0.7686 | 0.7808 | 0.9987 | 0.9986 | 0.8071 | 0.8095 |
| t=0,encoding=table | 0.405 | 0.9209 | 0.8400 | 0.9541 | 0.9238 | 0.9296 | 0.7811 | 0.7809 | 0.9980 | 0.9977 | 0.8071 | 0.8078 |
| t=1,encoding=set | 0.233 | 0.8445 | 0.5241 | 0.8661 | 0.8695 | 0.8634 | 0.6628 | 0.7425 | 0.9898 | 0.9902 | 0.7449 | 0.7803 |
| t=1,encoding=table | 0.233 | 0.8917 | 0.5619 | 0.9238 | 0.8913 | 0.8946 | 0.7452 | 0.7425 | 0.9868 | 0.9861 | 0.7449 | 0.7804 |
| t=3,encoding=set | 0.043 | 0.5014 | 0.1923 | 0.5182 | 0.5541 | 0.5124 | 0.3532 | 0.5046 | 0.1419 | 0.4579 | 0.3709 | 0.5796 |
| t=3,encoding=table | 0.043 | 0.6508 | 0.2243 | 0.6853 | 0.6588 | 0.6859 | 0.5048 | 0.5053 | 0.7327 | 0.7489 | 0.3709 | 0.5807 |

### `cut`, AUC

| condition | class 1 | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `nb` | `nb_cut` | `lr` | `lr_cut` | `gbt` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| t=-3,encoding=set | 0.890 | 0.9743 | 0.9877 | 0.9754 | 0.9812 | 0.9743 | 0.9603 | 0.9603 | 0.9935 | 0.9935 | 0.9718 | 0.9718 |
| t=-3,encoding=table | 0.890 | 0.9897 | 0.9890 | 0.9937 | 0.9900 | 0.9897 | 0.9603 | 0.9603 | 0.9968 | 0.9968 | 0.9718 | 0.9718 |
| t=-1,encoding=set | 0.597 | 0.9998 | 0.9979 | 0.9999 | 0.9999 | 0.9998 | 0.9617 | 0.9617 | 1.0000 | 1.0000 | 0.9740 | 0.9740 |
| t=-1,encoding=table | 0.597 | 0.9955 | 0.9921 | 0.9978 | 0.9954 | 0.9955 | 0.9617 | 0.9617 | 1.0000 | 1.0000 | 0.9740 | 0.9740 |
| t=0,encoding=set | 0.405 | 0.9999 | 0.9984 | 1.0000 | 1.0000 | 0.9999 | 0.9651 | 0.9651 | 1.0000 | 1.0000 | 0.9737 | 0.9737 |
| t=0,encoding=table | 0.405 | 0.9963 | 0.9934 | 0.9982 | 0.9962 | 0.9963 | 0.9651 | 0.9651 | 1.0000 | 1.0000 | 0.9737 | 0.9737 |
| t=1,encoding=set | 0.233 | 0.9901 | 0.9938 | 0.9911 | 0.9927 | 0.9901 | 0.9637 | 0.9637 | 0.9999 | 0.9999 | 0.9730 | 0.9730 |
| t=1,encoding=table | 0.233 | 0.9938 | 0.9917 | 0.9969 | 0.9939 | 0.9938 | 0.9637 | 0.9637 | 0.9998 | 0.9998 | 0.9730 | 0.9730 |
| t=3,encoding=set | 0.043 | 0.9609 | 0.9854 | 0.9654 | 0.9725 | 0.9609 | 0.9572 | 0.9572 | 0.9876 | 0.9876 | 0.9687 | 0.9687 |
| t=3,encoding=table | 0.043 | 0.9867 | 0.9875 | 0.9894 | 0.9870 | 0.9867 | 0.9572 | 0.9572 | 0.9915 | 0.9915 | 0.9687 | 0.9687 |

### `xor`, MCC

| condition | class 1 | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `nb` | `nb_cut` | `lr` | `lr_cut` | `gbt` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| encoding=set | 0.499 | 0.0007 | -0.0262 | 0.0013 | -0.0006 | -0.0007 | -0.0015 | -0.0009 | -0.0014 | -0.0010 | 0.9860 | 0.9846 |
| encoding=table | 0.499 | -0.0020 | 0.0052 | -0.0009 | -0.0014 | 0.0026 | -0.0019 | -0.0009 | -0.0025 | 0.0031 | 0.9860 | 0.9846 |

### `xor`, AUC

| condition | class 1 | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `nb` | `nb_cut` | `lr` | `lr_cut` | `gbt` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| encoding=set | 0.499 | 0.4999 | 0.4982 | 0.5002 | 0.5017 | 0.4999 | 0.5000 | 0.5000 | 0.4993 | 0.4993 | 0.9992 | 0.9992 |
| encoding=table | 0.499 | 0.4998 | 0.5000 | 0.4996 | 0.4998 | 0.4998 | 0.5000 | 0.5000 | 0.4994 | 0.4994 | 0.9992 | 0.9992 |

### `label_noise`, MCC

| condition | class 1 | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `nb` | `nb_cut` | `lr` | `lr_cut` | `gbt` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| flipped=0.0 | 0.404 | 0.9880 | 0.8171 | 0.9938 | 0.9876 | 0.9849 | 0.7638 | 0.7774 | 0.9990 | 0.9989 | 0.8081 | 0.8099 |
| flipped=0.05 | 0.404 | 0.8901 | 0.8215 | 0.7283 | 0.8934 | 0.8906 | 0.7433 | 0.7524 | 0.5678 | 0.8953 | 0.7525 | 0.7530 |
| flipped=0.1 | 0.404 | 0.7831 | 0.8114 | 0.5719 | 0.7840 | 0.7854 | 0.7205 | 0.7207 | 0.2570 | 0.8678 | 0.7005 | 0.6998 |
| flipped=0.2 | 0.404 | 0.5437 | 0.7989 | 0.4075 | 0.5467 | 0.5401 | 0.6536 | 0.6510 | 0.0000 | 0.8211 | 0.5903 | 0.5763 |
| flipped=0.3 | 0.404 | 0.3499 | 0.7758 | 0.2747 | 0.3520 | 0.3408 | 0.5238 | 0.5004 | 0.0000 | 0.7246 | 0.4513 | 0.4346 |

### `label_noise`, AUC

| condition | class 1 | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `nb` | `nb_cut` | `lr` | `lr_cut` | `gbt` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| flipped=0.0 | 0.404 | 0.9999 | 0.9987 | 1.0000 | 1.0000 | 0.9999 | 0.9640 | 0.9640 | 1.0000 | 1.0000 | 0.9736 | 0.9736 |
| flipped=0.05 | 0.404 | 0.9912 | 0.9977 | 0.9480 | 0.9918 | 0.9912 | 0.9555 | 0.9555 | 0.9914 | 0.9914 | 0.9564 | 0.9564 |
| flipped=0.1 | 0.404 | 0.9668 | 0.9966 | 0.8759 | 0.9670 | 0.9668 | 0.9450 | 0.9450 | 0.9870 | 0.9870 | 0.9356 | 0.9356 |
| flipped=0.2 | 0.404 | 0.8630 | 0.9918 | 0.7823 | 0.8626 | 0.8630 | 0.9153 | 0.9153 | 0.9765 | 0.9765 | 0.8854 | 0.8854 |
| flipped=0.3 | 0.404 | 0.7441 | 0.9797 | 0.6940 | 0.7445 | 0.7441 | 0.8501 | 0.8501 | 0.9480 | 0.9480 | 0.8079 | 0.8079 |

### `order`, MCC

| condition | class 1 | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `nb` | `nb_cut` | `lr` | `lr_cut` | `gbt` | `gbt_cut` | `hcbr_20` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| order=shuffled | 0.404 | 0.9826 | 0.8005 | 0.9921 | 0.9906 | 0.9873 | 0.7693 | 0.7817 | 0.9993 | 0.9991 | 0.8054 | 0.8073 | 0.9921 |
| order=negatives_first | 0.404 | 0.9363 | 0.8005 | 0.9816 | 0.9451 | 0.9841 | 0.7693 | 0.7817 | 0.9993 | 0.9991 | 0.8054 | 0.8073 | 0.9927 |
| order=positives_first | 0.404 | 0.9213 | 0.8005 | 0.9904 | 0.9392 | 0.9529 | 0.7693 | 0.7796 | 0.9991 | 0.9988 | 0.8054 | 0.8065 | 0.9927 |

### `order`, AUC

| condition | class 1 | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `nb` | `nb_cut` | `lr` | `lr_cut` | `gbt` | `gbt_cut` | `hcbr_20` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| order=shuffled | 0.404 | 0.9999 | 0.9985 | 1.0000 | 1.0000 | 0.9999 | 0.9652 | 0.9652 | 1.0000 | 1.0000 | 0.9729 | 0.9729 | 1.0000 |
| order=negatives_first | 0.404 | 0.9998 | 0.9985 | 1.0000 | 0.9999 | 0.9998 | 0.9652 | 0.9652 | 1.0000 | 1.0000 | 0.9729 | 0.9729 | 1.0000 |
| order=positives_first | 0.404 | 0.9980 | 0.9985 | 0.9999 | 0.9987 | 0.9980 | 0.9652 | 0.9652 | 1.0000 | 1.0000 | 0.9729 | 0.9729 | 1.0000 |

### `dimension`, MCC

| condition | class 1 | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `nb` | `nb_cut` | `lr` | `lr_cut` | `gbt` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| features=100 | 0.396 | 0.8956 | 0.8035 | 0.9058 | 0.8823 | 0.9053 | 0.6919 | 0.6961 | 0.9339 | 0.9395 | 0.7494 | 0.7474 |
| features=1000 | 0.396 | 0.8940 | 0.7875 | 0.9076 | 0.8943 | 0.8935 | 0.3391 | 0.3233 | 0.4550 | 0.7071 | 0.7349 | 0.7379 |
| features=10000 | 0.396 | 0.7558 | 0.7542 | 0.7591 | 0.7340 | 0.7984 | 0.0936 | 0.1095 | 0.0579 | 0.4027 | 0.6854 | 0.6931 |
| features=100000 | 0.396 | 0.5821 | 0.5821 | 0.5821 | 0.5716 | 0.5934 | 0.0091 | 0.0250 | 0.0048 | 0.1443 | 0.5913 | 0.6233 |

### `dimension`, AUC

| condition | class 1 | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `nb` | `nb_cut` | `lr` | `lr_cut` | `gbt` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| features=100 | 0.396 | 0.9942 | 0.9872 | 0.9952 | 0.9934 | 0.9942 | 0.9347 | 0.9347 | 0.9970 | 0.9970 | 0.9562 | 0.9562 |
| features=1000 | 0.396 | 0.9917 | 0.9852 | 0.9939 | 0.9922 | 0.9917 | 0.7379 | 0.7379 | 0.9489 | 0.9489 | 0.9525 | 0.9525 |
| features=10000 | 0.396 | 0.9725 | 0.9724 | 0.9727 | 0.9717 | 0.9725 | 0.5827 | 0.5827 | 0.7891 | 0.7891 | 0.9362 | 0.9362 |
| features=100000 | 0.396 | 0.8897 | 0.8897 | 0.8897 | 0.8895 | 0.8897 | 0.5264 | 0.5264 | 0.6117 | 0.6117 | 0.9039 | 0.9039 |

### `copies`, MCC

| condition | class 1 | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `nb` | `nb_cut` | `lr` | `lr_cut` | `gbt` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| kind=noise,copies=0 | 0.403 | 0.9833 | 0.8040 | 0.9935 | 0.9922 | 0.9818 | 0.7639 | 0.7782 | 0.9988 | 0.9984 | 0.8065 | 0.8102 |
| kind=noise,copies=1 | 0.403 | 0.9815 | 0.8048 | 0.9929 | 0.9861 | 0.9832 | 0.7625 | 0.7786 | 0.9989 | 0.9984 | 0.8039 | 0.8084 |
| kind=noise,copies=5 | 0.403 | 0.9875 | 0.4667 | 0.9945 | 0.9891 | 0.9890 | 0.7485 | 0.7617 | 0.9991 | 0.9991 | 0.8039 | 0.8084 |
| kind=noise,copies=20 | 0.403 | 0.9844 | 0.4507 | 0.9918 | 0.9858 | 0.9890 | 0.5953 | 0.6260 | 0.9992 | 0.9990 | 0.8039 | 0.8084 |
| kind=noise,copies=100 | 0.403 | 0.9882 | 0.4606 | 0.9911 | 0.9827 | 0.9860 | 0.1073 | 0.4513 | 0.9985 | 0.9977 | 0.8039 | 0.8084 |
| kind=signal,copies=5 | 0.403 | 0.9871 | 0.3727 | 0.9965 | 0.9695 | 0.9912 | 0.3876 | 0.6182 | 0.9991 | 0.9989 | 0.8065 | 0.8102 |
| kind=signal,copies=20 | 0.403 | 0.8750 | 0.3080 | 0.8696 | 0.8366 | 0.8743 | 0.1825 | 0.6126 | 0.9993 | 0.9991 | 0.8065 | 0.8102 |
| kind=signal,copies=100 | 0.403 | 0.9773 | 0.6528 | 0.9945 | 0.8538 | 0.9830 | 0.1819 | 0.5744 | 0.9976 | 0.9972 | 0.8065 | 0.8102 |

### `copies`, AUC

| condition | class 1 | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `nb` | `nb_cut` | `lr` | `lr_cut` | `gbt` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| kind=noise,copies=0 | 0.403 | 0.9999 | 0.9985 | 1.0000 | 0.9999 | 0.9999 | 0.9649 | 0.9649 | 1.0000 | 1.0000 | 0.9734 | 0.9734 |
| kind=noise,copies=1 | 0.403 | 0.9998 | 0.9978 | 0.9999 | 0.9999 | 0.9998 | 0.9647 | 0.9647 | 1.0000 | 1.0000 | 0.9731 | 0.9731 |
| kind=noise,copies=5 | 0.403 | 0.9999 | 0.7951 | 1.0000 | 0.9999 | 0.9999 | 0.9595 | 0.9595 | 1.0000 | 1.0000 | 0.9731 | 0.9731 |
| kind=noise,copies=20 | 0.403 | 0.9998 | 0.7042 | 0.9999 | 0.9999 | 0.9998 | 0.9021 | 0.9021 | 1.0000 | 1.0000 | 0.9731 | 0.9731 |
| kind=noise,copies=100 | 0.403 | 0.9995 | 0.7348 | 0.9997 | 0.9993 | 0.9995 | 0.7539 | 0.7539 | 1.0000 | 1.0000 | 0.9731 | 0.9731 |
| kind=signal,copies=5 | 0.403 | 1.0000 | 0.8171 | 1.0000 | 0.9998 | 1.0000 | 0.8620 | 0.8620 | 1.0000 | 1.0000 | 0.9734 | 0.9734 |
| kind=signal,copies=20 | 0.403 | 0.9903 | 0.8094 | 0.9912 | 0.9844 | 0.9903 | 0.8421 | 0.8421 | 1.0000 | 1.0000 | 0.9734 | 0.9734 |
| kind=signal,copies=100 | 0.403 | 0.9998 | 0.8196 | 0.9999 | 0.9831 | 0.9998 | 0.8421 | 0.8421 | 1.0000 | 1.0000 | 0.9734 | 0.9734 |

### Where the cuts fell on the made-up problems

As for the datasets: training cases above the cut, cases answered class 1, and the samples of the decision repetitions in which the arm answered one class only.

|  | `hcbr_cut` | `nb_cut` | `lr_cut` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: |
| cut, t=-3,encoding=set | 0.882 / 0.884 / 0 of 10 | 0.889 / 0.890 / 0 of 10 | 0.888 / 0.890 / 0 of 10 | 0.887 / 0.884 / 0 of 10 |
| cut, t=-3,encoding=table | 0.886 / 0.888 / 0 of 10 | 0.887 / 0.888 / 0 of 10 | 0.889 / 0.889 / 0 of 10 | 0.884 / 0.883 / 0 of 10 |
| cut, t=-1,encoding=set | 0.591 / 0.597 / 0 of 10 | 0.601 / 0.605 / 0 of 10 | 0.593 / 0.597 / 0 of 10 | 0.588 / 0.590 / 0 of 10 |
| cut, t=-1,encoding=table | 0.597 / 0.600 / 0 of 10 | 0.600 / 0.604 / 0 of 10 | 0.593 / 0.597 / 0 of 10 | 0.588 / 0.590 / 0 of 10 |
| cut, t=0,encoding=set | 0.406 / 0.405 / 0 of 10 | 0.406 / 0.403 / 0 of 10 | 0.405 / 0.405 / 0 of 10 | 0.402 / 0.404 / 0 of 10 |
| cut, t=0,encoding=table | 0.402 / 0.401 / 0 of 10 | 0.405 / 0.402 / 0 of 10 | 0.406 / 0.406 / 0 of 10 | 0.400 / 0.402 / 0 of 10 |
| cut, t=1,encoding=set | 0.238 / 0.242 / 0 of 10 | 0.249 / 0.252 / 0 of 10 | 0.233 / 0.232 / 0 of 10 | 0.234 / 0.238 / 0 of 10 |
| cut, t=1,encoding=table | 0.237 / 0.239 / 0 of 10 | 0.250 / 0.252 / 0 of 10 | 0.236 / 0.235 / 0 of 10 | 0.236 / 0.240 / 0 of 10 |
| cut, t=3,encoding=set | 0.047 / 0.047 / 0 of 10 | 0.050 / 0.051 / 0 of 10 | 0.036 / 0.032 / 0 of 10 | 0.048 / 0.050 / 0 of 10 |
| cut, t=3,encoding=table | 0.046 / 0.047 / 0 of 10 | 0.050 / 0.051 / 0 of 10 | 0.046 / 0.048 / 0 of 10 | 0.045 / 0.046 / 0 of 10 |
| xor, encoding=set | 0.493 / 0.493 / 1 of 10 **misplaced** | 0.430 / 0.430 / 0 of 10 | 0.376 / 0.374 / 0 of 10 | 0.497 / 0.500 / 0 of 10 |
| xor, encoding=table | 0.516 / 0.505 / 0 of 10 | 0.430 / 0.430 / 0 of 10 | 0.296 / 0.295 / 0 of 10 | 0.497 / 0.500 / 0 of 10 |
| label_noise, flipped=0.0 | 0.400 / 0.401 / 0 of 10 | 0.399 / 0.404 / 0 of 10 | 0.401 / 0.404 / 0 of 10 | 0.403 / 0.412 / 0 of 10 |
| label_noise, flipped=0.05 | 0.396 / 0.399 / 0 of 10 | 0.408 / 0.411 / 0 of 10 | 0.399 / 0.406 / 0 of 10 | 0.394 / 0.395 / 0 of 10 |
| label_noise, flipped=0.1 | 0.395 / 0.400 / 0 of 10 | 0.417 / 0.419 / 0 of 10 | 0.402 / 0.413 / 0 of 10 | 0.393 / 0.396 / 0 of 10 |
| label_noise, flipped=0.2 | 0.414 / 0.419 / 0 of 10 | 0.400 / 0.405 / 0 of 10 | 0.390 / 0.402 / 0 of 10 | 0.423 / 0.425 / 0 of 10 |
| label_noise, flipped=0.3 | 0.452 / 0.450 / 0 of 10 | 0.461 / 0.466 / 0 of 10 | 0.411 / 0.419 / 0 of 10 | 0.459 / 0.468 / 0 of 10 |
| order, order=shuffled | 0.409 / 0.404 / 0 of 10 | 0.410 / 0.406 / 0 of 10 | 0.411 / 0.404 / 0 of 10 | 0.406 / 0.402 / 0 of 10 |
| order, order=negatives_first | 0.410 / 0.404 / 0 of 10 | 0.410 / 0.406 / 0 of 10 | 0.411 / 0.404 / 0 of 10 | 0.406 / 0.402 / 0 of 10 |
| order, order=positives_first | 0.408 / 0.403 / 0 of 10 | 0.404 / 0.402 / 0 of 10 | 0.411 / 0.404 / 0 of 10 | 0.413 / 0.410 / 0 of 10 |
| dimension, features=100 | 0.400 / 0.404 / 0 of 10 | 0.403 / 0.403 / 0 of 10 | 0.402 / 0.400 / 0 of 10 | 0.398 / 0.387 / 0 of 10 |
| dimension, features=1000 | 0.389 / 0.390 / 0 of 10 | 0.467 / 0.465 / 0 of 10 | 0.426 / 0.442 / 0 of 10 | 0.411 / 0.401 / 0 of 10 |
| dimension, features=10000 | 0.392 / 0.397 / 0 of 10 | 0.401 / 0.423 / 0 of 10 | 0.388 / 0.383 / 0 of 10 | 0.417 / 0.407 / 0 of 10 |
| dimension, features=100000 | 0.387 / 0.389 / 0 of 10 | 0.562 / 0.635 / 0 of 10 | 0.509 / 0.511 / 0 of 10 | 0.425 / 0.427 / 0 of 10 |
| copies, kind=noise,copies=0 | 0.400 / 0.410 / 0 of 10 | 0.403 / 0.407 / 0 of 10 | 0.400 / 0.403 / 0 of 10 | 0.407 / 0.412 / 0 of 10 |
| copies, kind=noise,copies=1 | 0.400 / 0.404 / 0 of 10 | 0.406 / 0.410 / 0 of 10 | 0.400 / 0.404 / 0 of 10 | 0.400 / 0.403 / 0 of 10 |
| copies, kind=noise,copies=5 | 0.400 / 0.403 / 0 of 10 | 0.404 / 0.408 / 0 of 10 | 0.400 / 0.404 / 0 of 10 | 0.400 / 0.403 / 0 of 10 |
| copies, kind=noise,copies=20 | 0.400 / 0.404 / 0 of 10 | 0.342 / 0.338 / 0 of 10 | 0.400 / 0.403 / 0 of 10 | 0.400 / 0.403 / 0 of 10 |
| copies, kind=noise,copies=100 | 0.402 / 0.406 / 0 of 10 | 0.185 / 0.163 / 0 of 10 | 0.401 / 0.404 / 0 of 10 | 0.400 / 0.403 / 0 of 10 |
| copies, kind=signal,copies=5 | 0.403 / 0.405 / 0 of 10 | 0.557 / 0.558 / 0 of 10 | 0.401 / 0.404 / 0 of 10 | 0.407 / 0.412 / 0 of 10 |
| copies, kind=signal,copies=20 | 0.411 / 0.426 / 0 of 10 | 0.561 / 0.563 / 0 of 10 | 0.400 / 0.404 / 0 of 10 | 0.407 / 0.412 / 0 of 10 |
| copies, kind=signal,copies=100 | 0.401 / 0.405 / 0 of 10 | 0.574 / 0.562 / 0 of 10 | 0.400 / 0.403 / 0 of 10 | 0.407 / 0.412 / 0 of 10 |

### Penalties `lr` chose on the made-up problems

- `cut`: alpha=0.1 (47), alpha=0.01 (36), alpha=10.0 (7), alpha=10000.0 (6), alpha=1.0 (3), alpha=1000.0 (1)
- `xor`: alpha=0.01 (6), alpha=100.0 (5), alpha=10000.0 (4), alpha=1000.0 (3), alpha=0.1 (1), alpha=1.0 (1)
- `label_noise`: alpha=10000.0 (27), alpha=100.0 (10), alpha=0.1 (6), alpha=0.01 (4), alpha=1000.0 (3)
- `order`: alpha=0.1 (15), alpha=0.01 (15)
- `dimension`: alpha=10000.0 (12), alpha=0.01 (10), alpha=100.0 (7), alpha=10.0 (6), alpha=1.0 (3), alpha=1000.0 (2)
- `copies`: alpha=0.01 (40), alpha=0.1 (40)

## Seconds

One split of each dataset, one arm after the other, one thread: fitting and answering, with the choices an arm makes on its training rows. Seed 7000, at the commit of the run. No score is kept from this pass.

The seconds do not cover the same work in every arm. Turning the table into sets of features is counted for `hcbr_raw`, `hcbr_b4` and `hcbr_b64`, which each encode their own sets, and not for the arms that read the sets of the default intervals (`hcbr`, `hcbr_0`, `hcbr_5`, `hcbr_same`, `hcbr_cut`, `nb`, `nb_cut`, `lr`, `lr_cut`) nor for `hcbr_cv`, which finds its three encodings already made. `lr_raw`, `rf`, `gbt` and `gbt_cut` are counted with their own preparation of the columns. To compare `hcbr` with those, read `hcbr_b4` or `hcbr_b64`: the same algorithm with its encoding counted.

| dataset | training rows | `hcbr` | `hcbr_0` | `hcbr_5` | `hcbr_same` | `hcbr_cut` | `hcbr_raw` | `hcbr_b4` | `hcbr_b64` | `hcbr_cv` | `nb` | `nb_cut` | `lr` | `lr_cut` | `lr_raw` | `rf` | `gbt` | `gbt_cut` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| blood-transfusion-service-center | 498 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 | 0.01 | 0.04 | 0.04 | 0.09 | 0.15 | 0.01 | 0.07 |
| diabetes | 512 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.03 | 0.00 | 0.01 | 0.04 | 0.05 | 0.07 | 0.17 | 0.01 | 0.10 |
| credit-g | 666 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.03 | 0.00 | 0.01 | 0.06 | 0.07 | 0.19 | 0.20 | 0.03 | 0.17 |
| qsar-biodeg | 702 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.01 | 0.01 | 0.03 | 0.00 | 0.01 | 0.08 | 0.11 | 0.17 | 0.23 | 0.04 | 0.34 |
| Fitness_Club | 1000 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.03 | 0.00 | 0.01 | 0.05 | 0.07 | 0.12 | 0.22 | 0.02 | 0.18 |
| Is-this-a-good-customer | 1148 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.03 | 0.00 | 0.01 | 0.05 | 0.06 | 0.16 | 0.23 | 0.03 | 0.20 |
| Marketing_Campaign | 1493 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.01 | 0.01 | 0.04 | 0.00 | 0.01 | 0.08 | 0.11 | 0.21 | 0.41 | 0.05 | 0.39 |
| hazelnut-spread-contaminant-detection | 1600 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.02 | 0.02 | 0.04 | 0.00 | 0.01 | 0.06 | 0.08 | 0.14 | 0.73 | 0.10 | 0.99 |
| seismic-bumps | 1722 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.01 | 0.01 | 0.03 | 0.00 | 0.01 | 0.06 | 0.08 | 0.16 | 0.29 | 0.04 | 0.30 |
| Bioresponse | 2500 | 0.09 | 0.08 | 0.11 | 0.09 | 0.60 | 0.44 | 1.23 | 1.05 | 1.50 | 0.04 | 0.21 | 7.80 | 10.72 | 3.42 | 1.89 | 0.56 | 5.60 |
| churn | 3333 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 | 0.02 | 0.02 | 0.05 | 0.00 | 0.01 | 0.08 | 0.11 | 0.23 | 0.99 | 0.07 | 0.54 |
| polish_companies_bankruptcy | 3940 | 0.01 | 0.00 | 0.01 | 0.01 | 0.04 | 0.09 | 0.10 | 0.11 | 0.10 | 0.00 | 0.02 | 0.17 | 0.28 | 0.48 | 3.50 | 0.38 | 3.85 |
| taiwanese_bankruptcy_prediction | 4546 | 0.01 | 0.01 | 0.01 | 0.01 | 0.06 | 0.13 | 0.18 | 0.21 | 0.16 | 0.00 | 0.03 | 0.19 | 0.28 | 0.57 | 3.23 | 0.36 | 3.68 |
| NATICUSdroid | 4994 | 0.01 | 0.01 | 0.01 | 0.01 | 0.06 | 0.04 | 0.06 | 0.07 | 0.16 | 0.00 | 0.03 | 0.54 | 0.87 | 1.20 | 0.70 | 0.12 | 0.63 |
| coil2000_insurance_policies | 6548 | 0.01 | 0.01 | 0.01 | 0.01 | 0.08 | 0.04 | 0.21 | 0.14 | 0.23 | 0.01 | 0.04 | 0.96 | 1.18 | 0.68 | 1.67 | 0.13 | 1.02 |
| Bank_Customer_Churn | 6666 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.01 | 0.02 | 0.02 | 0.06 | 0.00 | 0.02 | 0.11 | 0.19 | 0.24 | 1.48 | 0.07 | 0.55 |
| heloc | 6972 | 0.00 | 0.00 | 0.00 | 0.00 | 0.03 | 0.02 | 0.08 | 0.07 | 0.10 | 0.00 | 0.02 | 0.20 | 0.28 | 0.32 | 2.10 | 0.10 | 0.76 |
| jm1 | 7256 | 0.00 | 0.00 | 0.00 | 0.00 | 0.03 | 0.03 | 0.08 | 0.07 | 0.09 | 0.00 | 0.02 | 0.29 | 0.34 | 0.36 | 2.50 | 0.12 | 0.93 |
| E-CommereShippingData | 7332 | 0.00 | 0.00 | 0.00 | 0.00 | 0.03 | 0.01 | 0.03 | 0.02 | 0.07 | 0.00 | 0.02 | 0.12 | 0.21 | 0.26 | 1.61 | 0.06 | 0.45 |
| online_shoppers_intention | 8220 | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 | 0.02 | 0.05 | 0.04 | 0.08 | 0.00 | 0.03 | 0.19 | 0.23 | 0.48 | 1.60 | 0.09 | 0.72 |
| in_vehicle_coupon_recommendation | 8456 | 0.01 | 0.00 | 0.01 | 0.01 | 0.04 | 0.02 | 0.03 | 0.03 | 0.10 | 0.00 | 0.03 | 0.23 | 0.34 | 0.76 | 1.71 | 0.14 | 0.96 |
| HR_Analytics_Job_Change_of_Data_Scientists | 12772 | 0.00 | 0.00 | 0.01 | 0.00 | 0.04 | 0.02 | 0.03 | 0.03 | 0.10 | 0.00 | 0.03 | 0.36 | 0.48 | 0.72 | 2.50 | 0.14 | 0.95 |
| credit_card_clients_default | 20000 | 0.01 | 0.01 | 0.01 | 0.01 | 0.09 | 0.09 | 0.20 | 0.20 | 0.24 | 0.01 | 0.05 | 0.54 | 0.74 | 0.88 | 8.59 | 0.20 | 1.56 |
| Amazon_employee_access | 21846 | 0.01 | 0.01 | 0.01 | 0.01 | 0.06 | 0.02 | 0.03 | 0.03 | 0.13 | 0.00 | 0.04 | 0.74 | 1.25 | 0.94 | 5.32 | 0.41 | 2.71 |
| bank-marketing | 30140 | 0.01 | 0.01 | 0.01 | 0.01 | 0.09 | 0.04 | 0.10 | 0.09 | 0.22 | 0.00 | 0.05 | 0.31 | 0.57 | 0.87 | 5.76 | 0.27 | 1.60 |
| kddcup09_appetency | 33333 | 0.06 | 0.05 | 0.06 | 0.06 | 0.43 | 0.64 | 1.11 | 1.13 | 0.96 | 0.02 | 0.19 | 3.91 | 5.43 | 56.77 | 23.00 | 2.55 | 19.75 |
| Diabetes130US | 47678 | 0.07 | 0.07 | 0.08 | 0.07 | 0.56 | 0.26 | 0.54 | 0.49 | 1.00 | 0.03 | 0.27 | 9.52 | 11.69 | 11.67 | 11.26 | 0.73 | 4.20 |
| APSFailure | 50666 | 0.15 | 0.15 | 0.17 | 0.15 | 1.09 | 1.97 | 3.42 | 3.79 | 2.69 | 0.06 | 0.42 | 5.86 | 8.89 | 13.16 | 99.63 | 2.44 | 24.41 |
| customer_satisfaction_in_airline | 86586 | 0.04 | 0.04 | 0.05 | 0.04 | 0.36 | 0.17 | 0.41 | 0.40 | 0.85 | 0.02 | 0.20 | 2.29 | 4.51 | 5.46 | 19.11 | 0.88 | 5.39 |
| GiveMeSomeCredit | 100000 | 0.02 | 0.02 | 0.03 | 0.03 | 0.25 | 0.17 | 0.41 | 0.32 | 0.59 | 0.01 | 0.15 | 0.88 | 1.43 | 1.65 | 32.97 | 0.74 | 5.20 |
