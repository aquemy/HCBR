# Results: support policy and number of epochs

Written by `analyze.py` from `results/folds.csv.xz`; nothing here is edited by hand. The question,
the procedure and the rule applied below are in [PROTOCOL.md](PROTOCOL.md), which was
committed before the run.

Run: commit `d0dd61975811390498d2d70a8c6c333c255e01ad`, hcbr 0.2.0 (extension SHA-256 `44d984dde0355083bec83e092c4c9c941260d76786588feb6611a5666a6e675f`), Python 3.12.9, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, macOS-15.7.1-arm64-arm-64bit; 536.8 s. 20 repetitions per set.

Unless a heading says otherwise, the training cases of a fold are in a random order,
drawn anew for each fold of each repetition.

## Decision

**Defaults: `support_policy="all_cases"`, `epochs=1`.**

Arms that no other arm is preferred to, in the order of the protocol; the defaults are
the first: `all_cases, 1 epoch`; `all_cases, 5 epochs`; `same_class, 1 epoch`; `same_class, 5 epochs`.

The MCC of these defaults is not an estimate of performance on new data: the defaults
were chosen on these folds.

Deviations from the protocol: none.

## Every pair of arms

Differences are A minus B in MCC. `resolved` counts the datasets on which the
difference is resolved in favour of each arm.

| A | B | resolved for A | resolved for B | mean difference | preferred |
|---|---|---:|---:|---:|---|
| all_cases, 0 epochs | all_cases, 1 epoch | 0 | 7 | -0.1445 | all_cases, 1 epoch |
| all_cases, 0 epochs | all_cases, 5 epochs | 1 | 5 | -0.0876 | all_cases, 5 epochs |
| all_cases, 0 epochs | all_cases, 20 epochs | 1 | 5 | -0.0640 | all_cases, 20 epochs |
| all_cases, 0 epochs | same_class, 0 epochs | 0 | 1 | -0.0081 | neither |
| all_cases, 0 epochs | same_class, 1 epoch | 0 | 7 | -0.1499 | same_class, 1 epoch |
| all_cases, 0 epochs | same_class, 5 epochs | 2 | 5 | -0.0962 | same_class, 5 epochs |
| all_cases, 0 epochs | same_class, 20 epochs | 2 | 5 | -0.0698 | same_class, 20 epochs |
| all_cases, 1 epoch | all_cases, 5 epochs | 3 | 2 | +0.0569 | neither |
| all_cases, 1 epoch | all_cases, 20 epochs | 4 | 2 | +0.0805 | neither |
| all_cases, 1 epoch | same_class, 0 epochs | 7 | 0 | +0.1364 | all_cases, 1 epoch |
| all_cases, 1 epoch | same_class, 1 epoch | 0 | 2 | -0.0054 | neither |
| all_cases, 1 epoch | same_class, 5 epochs | 3 | 1 | +0.0483 | neither |
| all_cases, 1 epoch | same_class, 20 epochs | 4 | 1 | +0.0747 | all_cases, 1 epoch |
| all_cases, 5 epochs | all_cases, 20 epochs | 2 | 0 | +0.0236 | neither |
| all_cases, 5 epochs | same_class, 0 epochs | 4 | 2 | +0.0795 | neither |
| all_cases, 5 epochs | same_class, 1 epoch | 1 | 3 | -0.0624 | neither |
| all_cases, 5 epochs | same_class, 5 epochs | 1 | 1 | -0.0086 | neither |
| all_cases, 5 epochs | same_class, 20 epochs | 4 | 1 | +0.0178 | all_cases, 5 epochs |
| all_cases, 20 epochs | same_class, 0 epochs | 4 | 2 | +0.0559 | neither |
| all_cases, 20 epochs | same_class, 1 epoch | 1 | 4 | -0.0860 | same_class, 1 epoch |
| all_cases, 20 epochs | same_class, 5 epochs | 1 | 3 | -0.0322 | neither |
| all_cases, 20 epochs | same_class, 20 epochs | 1 | 1 | -0.0058 | neither |
| same_class, 0 epochs | same_class, 1 epoch | 0 | 7 | -0.1419 | same_class, 1 epoch |
| same_class, 0 epochs | same_class, 5 epochs | 2 | 5 | -0.0881 | same_class, 5 epochs |
| same_class, 0 epochs | same_class, 20 epochs | 2 | 5 | -0.0617 | same_class, 20 epochs |
| same_class, 1 epoch | same_class, 5 epochs | 3 | 1 | +0.0537 | neither |
| same_class, 1 epoch | same_class, 20 epochs | 5 | 1 | +0.0801 | same_class, 1 epoch |
| same_class, 5 epochs | same_class, 20 epochs | 3 | 0 | +0.0264 | same_class, 5 epochs |

## The defaults against each other arm

### all_cases, 0 epochs against all_cases, 1 epoch

| dataset | all_cases, 0 epochs minus all_cases, 1 epoch | sigma | z | resolved |
|---|---:|---:|---:|---|
| adult | -0.0547 | 0.0034 | -71.5 | yes, all_cases, 1 epoch |
| breast | -0.0713 | 0.0050 | -63.2 | yes, all_cases, 1 epoch |
| heart | -0.0196 | 0.0243 | -3.6 | yes, all_cases, 1 epoch |
| mushrooms | -0.1708 | 0.0041 | -186.6 | yes, all_cases, 1 epoch |
| phishing | -0.0477 | 0.0080 | -26.8 | yes, all_cases, 1 epoch |
| skin | -0.3513 | 0.0019 | -819.0 | yes, all_cases, 1 epoch |
| splice | -0.2960 | 0.0038 | -351.5 | yes, all_cases, 1 epoch |

Resolved for all_cases, 0 epochs: 0. Resolved for all_cases, 1 epoch: 7. Mean difference over the datasets: -0.1445. Preferred: **all_cases, 1 epoch**.

### all_cases, 1 epoch against all_cases, 5 epochs

| dataset | all_cases, 1 epoch minus all_cases, 5 epochs | sigma | z | resolved |
|---|---:|---:|---:|---|
| adult | +0.0519 | 0.0077 | +30.3 | yes, all_cases, 1 epoch |
| breast | -0.0138 | 0.0053 | -11.6 | yes, all_cases, 5 epochs |
| heart | +0.0556 | 0.0306 | +8.1 | yes, all_cases, 1 epoch |
| mushrooms | -0.0291 | 0.0043 | -30.1 | yes, all_cases, 5 epochs |
| phishing | +0.0014 | 0.0061 | +1.0 | no |
| skin | +0.3287 | 0.0074 | +198.0 | yes, all_cases, 1 epoch |
| splice | +0.0039 | 0.0055 | +3.2 | no |

Resolved for all_cases, 1 epoch: 3. Resolved for all_cases, 5 epochs: 2. Mean difference over the datasets: +0.0569. Preferred: **neither**.

### all_cases, 1 epoch against all_cases, 20 epochs

| dataset | all_cases, 1 epoch minus all_cases, 20 epochs | sigma | z | resolved |
|---|---:|---:|---:|---|
| adult | +0.0523 | 0.0070 | +33.5 | yes, all_cases, 1 epoch |
| breast | -0.0105 | 0.0085 | -5.5 | yes, all_cases, 20 epochs |
| heart | +0.1971 | 0.0394 | +22.4 | yes, all_cases, 1 epoch |
| mushrooms | -0.0312 | 0.0040 | -34.8 | yes, all_cases, 20 epochs |
| phishing | +0.0041 | 0.0071 | +2.6 | no |
| skin | +0.3357 | 0.0074 | +203.6 | yes, all_cases, 1 epoch |
| splice | +0.0161 | 0.0058 | +12.5 | yes, all_cases, 1 epoch |

Resolved for all_cases, 1 epoch: 4. Resolved for all_cases, 20 epochs: 2. Mean difference over the datasets: +0.0805. Preferred: **neither**.

### all_cases, 1 epoch against same_class, 0 epochs

| dataset | all_cases, 1 epoch minus same_class, 0 epochs | sigma | z | resolved |
|---|---:|---:|---:|---|
| adult | +0.0536 | 0.0037 | +64.0 | yes, all_cases, 1 epoch |
| breast | +0.0700 | 0.0047 | +67.2 | yes, all_cases, 1 epoch |
| heart | +0.0167 | 0.0191 | +3.9 | yes, all_cases, 1 epoch |
| mushrooms | +0.1708 | 0.0041 | +186.7 | yes, all_cases, 1 epoch |
| phishing | +0.0431 | 0.0079 | +24.4 | yes, all_cases, 1 epoch |
| skin | +0.3050 | 0.0020 | +678.9 | yes, all_cases, 1 epoch |
| splice | +0.2958 | 0.0038 | +346.9 | yes, all_cases, 1 epoch |

Resolved for all_cases, 1 epoch: 7. Resolved for same_class, 0 epochs: 0. Mean difference over the datasets: +0.1364. Preferred: **all_cases, 1 epoch**.

### all_cases, 1 epoch against same_class, 1 epoch

| dataset | all_cases, 1 epoch minus same_class, 1 epoch | sigma | z | resolved |
|---|---:|---:|---:|---|
| adult | +0.0021 | 0.0029 | +3.1 | no |
| breast | -0.0123 | 0.0045 | -12.2 | yes, same_class, 1 epoch |
| heart | -0.0109 | 0.0196 | -2.5 | no |
| mushrooms | -0.0008 | 0.0043 | -0.9 | no |
| phishing | +0.0006 | 0.0061 | +0.5 | no |
| skin | -0.0175 | 0.0029 | -27.2 | yes, same_class, 1 epoch |
| splice | +0.0007 | 0.0033 | +0.9 | no |

Resolved for all_cases, 1 epoch: 0. Resolved for same_class, 1 epoch: 2. Mean difference over the datasets: -0.0054. Preferred: **neither**.

### all_cases, 1 epoch against same_class, 5 epochs

| dataset | all_cases, 1 epoch minus same_class, 5 epochs | sigma | z | resolved |
|---|---:|---:|---:|---|
| adult | +0.0681 | 0.0085 | +35.8 | yes, all_cases, 1 epoch |
| breast | -0.0078 | 0.0094 | -3.7 | no |
| heart | +0.0486 | 0.0297 | +7.3 | yes, all_cases, 1 epoch |
| mushrooms | -0.0290 | 0.0042 | -31.1 | yes, same_class, 5 epochs |
| phishing | -0.0008 | 0.0059 | -0.6 | no |
| skin | +0.2553 | 0.0101 | +113.0 | yes, all_cases, 1 epoch |
| splice | +0.0035 | 0.0048 | +3.3 | no |

Resolved for all_cases, 1 epoch: 3. Resolved for same_class, 5 epochs: 1. Mean difference over the datasets: +0.0483. Preferred: **neither**.

### all_cases, 1 epoch against same_class, 20 epochs

| dataset | all_cases, 1 epoch minus same_class, 20 epochs | sigma | z | resolved |
|---|---:|---:|---:|---|
| adult | +0.0673 | 0.0066 | +45.6 | yes, all_cases, 1 epoch |
| breast | -0.0009 | 0.0082 | -0.5 | no |
| heart | +0.2028 | 0.0394 | +23.0 | yes, all_cases, 1 epoch |
| mushrooms | -0.0311 | 0.0041 | -34.3 | yes, same_class, 20 epochs |
| phishing | +0.0004 | 0.0056 | +0.3 | no |
| skin | +0.2674 | 0.0106 | +113.3 | yes, all_cases, 1 epoch |
| splice | +0.0169 | 0.0067 | +11.3 | yes, all_cases, 1 epoch |

Resolved for all_cases, 1 epoch: 4. Resolved for same_class, 20 epochs: 1. Mean difference over the datasets: +0.0747. Preferred: **all_cases, 1 epoch**.

## The two policies at the same level

### 0 epochs

| dataset | all_cases, 0 epochs minus same_class, 0 epochs | sigma | z | resolved |
|---|---:|---:|---:|---|
| adult | -0.0011 | 0.0007 | -7.0 | no |
| breast | -0.0013 | 0.0044 | -1.3 | no |
| heart | -0.0028 | 0.0102 | -1.2 | no |
| mushrooms | +0.0000 | 0.0000 | +inf | no |
| phishing | -0.0046 | 0.0008 | -26.5 | no |
| skin | -0.0464 | 0.0004 | -516.0 | yes, same_class, 0 epochs |
| splice | -0.0002 | 0.0009 | -1.2 | no |

Resolved for all_cases, 0 epochs: 0. Resolved for same_class, 0 epochs: 1. Mean difference over the datasets: -0.0081. Preferred: **neither**.

### 1 epoch

| dataset | all_cases, 1 epoch minus same_class, 1 epoch | sigma | z | resolved |
|---|---:|---:|---:|---|
| adult | +0.0021 | 0.0029 | +3.1 | no |
| breast | -0.0123 | 0.0045 | -12.2 | yes, same_class, 1 epoch |
| heart | -0.0109 | 0.0196 | -2.5 | no |
| mushrooms | -0.0008 | 0.0043 | -0.9 | no |
| phishing | +0.0006 | 0.0061 | +0.5 | no |
| skin | -0.0175 | 0.0029 | -27.2 | yes, same_class, 1 epoch |
| splice | +0.0007 | 0.0033 | +0.9 | no |

Resolved for all_cases, 1 epoch: 0. Resolved for same_class, 1 epoch: 2. Mean difference over the datasets: -0.0054. Preferred: **neither**.

### 5 epochs

| dataset | all_cases, 5 epochs minus same_class, 5 epochs | sigma | z | resolved |
|---|---:|---:|---:|---|
| adult | +0.0162 | 0.0103 | +7.0 | yes, all_cases, 5 epochs |
| breast | +0.0061 | 0.0070 | +3.9 | no |
| heart | -0.0069 | 0.0207 | -1.5 | no |
| mushrooms | +0.0001 | 0.0009 | +0.6 | no |
| phishing | -0.0021 | 0.0032 | -3.0 | no |
| skin | -0.0733 | 0.0131 | -25.0 | yes, same_class, 5 epochs |
| splice | -0.0004 | 0.0029 | -0.6 | no |

Resolved for all_cases, 5 epochs: 1. Resolved for same_class, 5 epochs: 1. Mean difference over the datasets: -0.0086. Preferred: **neither**.

### 20 epochs

| dataset | all_cases, 20 epochs minus same_class, 20 epochs | sigma | z | resolved |
|---|---:|---:|---:|---|
| adult | +0.0151 | 0.0080 | +8.4 | yes, all_cases, 20 epochs |
| breast | +0.0096 | 0.0102 | +4.2 | no |
| heart | +0.0058 | 0.0262 | +1.0 | no |
| mushrooms | +0.0001 | 0.0005 | +0.6 | no |
| phishing | -0.0037 | 0.0053 | -3.1 | no |
| skin | -0.0683 | 0.0132 | -23.1 | yes, same_class, 20 epochs |
| splice | +0.0008 | 0.0040 | +0.9 | no |

Resolved for all_cases, 20 epochs: 1. Resolved for same_class, 20 epochs: 1. Mean difference over the datasets: -0.0058. Preferred: **neither**.

## MCC of each arm

Mean over the repetitions of the decision set, with the standard deviation over
those repetitions in brackets. Columns: policy, epochs.

| dataset | all_cases, 0 | all_cases, 1 | all_cases, 5 | all_cases, 20 | same_class, 0 | same_class, 1 | same_class, 5 | same_class, 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adult | 0.4606 (0.0004) | 0.5153 (0.0035) | 0.4634 (0.0067) | 0.4631 (0.0066) | 0.4617 (0.0005) | 0.5133 (0.0043) | 0.4472 (0.0066) | 0.4480 (0.0061) |
| breast | 0.8350 (0.0026) | 0.9063 (0.0070) | 0.9202 (0.0058) | 0.9168 (0.0073) | 0.8363 (0.0019) | 0.9186 (0.0070) | 0.9141 (0.0078) | 0.9072 (0.0112) |
| heart | 0.6440 (0.0134) | 0.6636 (0.0264) | 0.6080 (0.0219) | 0.4665 (0.0262) | 0.6469 (0.0115) | 0.6745 (0.0174) | 0.6150 (0.0216) | 0.4608 (0.0329) |
| mushrooms | 0.7970 (0.0001) | 0.9678 (0.0044) | 0.9969 (0.0006) | 0.9990 (0.0004) | 0.7970 (0.0000) | 0.9686 (0.0039) | 0.9967 (0.0007) | 0.9989 (0.0005) |
| phishing | 0.8063 (0.0008) | 0.8540 (0.0057) | 0.8526 (0.0054) | 0.8499 (0.0033) | 0.8109 (0.0005) | 0.8533 (0.0065) | 0.8547 (0.0055) | 0.8536 (0.0047) |
| skin | 0.5123 (0.0005) | 0.8636 (0.0020) | 0.5350 (0.0088) | 0.5279 (0.0085) | 0.5587 (0.0003) | 0.8812 (0.0030) | 0.6083 (0.0118) | 0.5962 (0.0119) |
| splice | 0.5788 (0.0015) | 0.8749 (0.0039) | 0.8709 (0.0052) | 0.8588 (0.0053) | 0.5791 (0.0014) | 0.8742 (0.0043) | 0.8713 (0.0052) | 0.8579 (0.0047) |
| **mean** | 0.6620 | 0.8065 | 0.7496 | 0.7260 | 0.6701 | 0.8119 | 0.7582 | 0.7318 |

## Accuracy of each arm

Mean over the repetitions of the decision set, with the standard deviation over
those repetitions in brackets. Columns: policy, epochs.

| dataset | all_cases, 0 | all_cases, 1 | all_cases, 5 | all_cases, 20 | same_class, 0 | same_class, 1 | same_class, 5 | same_class, 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adult | 0.7146 (0.0002) | 0.8228 (0.0013) | 0.8023 (0.0018) | 0.8014 (0.0020) | 0.7648 (0.0002) | 0.8222 (0.0012) | 0.8119 (0.0017) | 0.8133 (0.0018) |
| breast | 0.9219 (0.0014) | 0.9571 (0.0033) | 0.9635 (0.0026) | 0.9619 (0.0032) | 0.9259 (0.0008) | 0.9625 (0.0030) | 0.9605 (0.0033) | 0.9574 (0.0051) |
| heart | 0.8213 (0.0063) | 0.8283 (0.0142) | 0.8015 (0.0124) | 0.7331 (0.0129) | 0.8233 (0.0053) | 0.8337 (0.0091) | 0.8043 (0.0117) | 0.7302 (0.0160) |
| mushrooms | 0.8937 (0.0000) | 0.9837 (0.0023) | 0.9984 (0.0003) | 0.9995 (0.0002) | 0.8936 (0.0000) | 0.9842 (0.0020) | 0.9984 (0.0004) | 0.9994 (0.0002) |
| phishing | 0.9040 (0.0004) | 0.9266 (0.0034) | 0.9265 (0.0030) | 0.9254 (0.0019) | 0.9067 (0.0002) | 0.9263 (0.0039) | 0.9275 (0.0032) | 0.9270 (0.0027) |
| skin | 0.7218 (0.0004) | 0.9534 (0.0007) | 0.8174 (0.0048) | 0.8131 (0.0049) | 0.7904 (0.0002) | 0.9606 (0.0009) | 0.8777 (0.0035) | 0.8732 (0.0036) |
| splice | 0.7475 (0.0010) | 0.9372 (0.0021) | 0.9351 (0.0026) | 0.9291 (0.0027) | 0.7476 (0.0010) | 0.9368 (0.0022) | 0.9353 (0.0027) | 0.9286 (0.0025) |
| **mean** | 0.8178 | 0.9156 | 0.8921 | 0.8805 | 0.8361 | 0.9180 | 0.9022 | 0.8899 |

## Training cases in the order of the file, for the record

The same folds, with the training cases of each fold in the order of the dataset file.
These numbers decide nothing: an order that is the same in every repetition is not
sampled, so its effect cannot be told from that of the arms.

### MCC of each arm, order of the file

| dataset | all_cases, 0 | all_cases, 1 | all_cases, 5 | all_cases, 20 | same_class, 0 | same_class, 1 | same_class, 5 | same_class, 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adult | 0.4606 (0.0004) | 0.5090 (0.0023) | 0.4558 (0.0071) | 0.4569 (0.0070) | 0.4617 (0.0005) | 0.5093 (0.0016) | 0.4539 (0.0033) | 0.4525 (0.0029) |
| breast | 0.8350 (0.0026) | 0.9050 (0.0057) | 0.9181 (0.0055) | 0.9164 (0.0084) | 0.8363 (0.0019) | 0.9156 (0.0034) | 0.9116 (0.0082) | 0.9015 (0.0102) |
| heart | 0.6440 (0.0134) | 0.6509 (0.0189) | 0.6129 (0.0207) | 0.4655 (0.0261) | 0.6469 (0.0115) | 0.6524 (0.0118) | 0.6124 (0.0201) | 0.4572 (0.0312) |
| mushrooms | 0.7970 (0.0001) | 0.7854 (0.0015) | 0.8267 (0.0020) | 0.9990 (0.0004) | 0.7970 (0.0000) | 0.7857 (0.0015) | 0.8258 (0.0021) | 0.9989 (0.0004) |
| phishing | 0.8063 (0.0008) | 0.8319 (0.0049) | 0.8361 (0.0036) | 0.8262 (0.0020) | 0.8109 (0.0005) | 0.8352 (0.0049) | 0.8357 (0.0028) | 0.8255 (0.0032) |
| skin | 0.5123 (0.0005) | 0.8479 (0.0026) | 0.4924 (0.0099) | 0.4710 (0.0100) | 0.5587 (0.0003) | 0.8433 (0.0019) | 0.5899 (0.0108) | 0.5760 (0.0112) |
| splice | 0.5788 (0.0015) | 0.8733 (0.0031) | 0.8637 (0.0043) | 0.8536 (0.0047) | 0.5791 (0.0014) | 0.8734 (0.0038) | 0.8641 (0.0035) | 0.8531 (0.0044) |
| **mean** | 0.6620 | 0.7719 | 0.7151 | 0.7127 | 0.6701 | 0.7736 | 0.7276 | 0.7235 |

### Accuracy of each arm, order of the file

| dataset | all_cases, 0 | all_cases, 1 | all_cases, 5 | all_cases, 20 | same_class, 0 | same_class, 1 | same_class, 5 | same_class, 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adult | 0.7146 (0.0002) | 0.8239 (0.0005) | 0.7984 (0.0020) | 0.7974 (0.0023) | 0.7648 (0.0002) | 0.8239 (0.0005) | 0.8135 (0.0010) | 0.8153 (0.0010) |
| breast | 0.9219 (0.0014) | 0.9566 (0.0025) | 0.9626 (0.0025) | 0.9617 (0.0038) | 0.9259 (0.0008) | 0.9610 (0.0015) | 0.9594 (0.0036) | 0.9549 (0.0046) |
| heart | 0.8213 (0.0063) | 0.8165 (0.0094) | 0.8039 (0.0099) | 0.7333 (0.0127) | 0.8233 (0.0053) | 0.8176 (0.0060) | 0.8037 (0.0107) | 0.7287 (0.0146) |
| mushrooms | 0.8937 (0.0000) | 0.8887 (0.0008) | 0.9061 (0.0011) | 0.9995 (0.0002) | 0.8936 (0.0000) | 0.8885 (0.0008) | 0.9056 (0.0013) | 0.9995 (0.0002) |
| phishing | 0.9040 (0.0004) | 0.9141 (0.0029) | 0.9176 (0.0019) | 0.9125 (0.0010) | 0.9067 (0.0002) | 0.9163 (0.0029) | 0.9173 (0.0016) | 0.9120 (0.0018) |
| skin | 0.7218 (0.0004) | 0.9487 (0.0008) | 0.7898 (0.0061) | 0.7750 (0.0063) | 0.7904 (0.0002) | 0.9490 (0.0006) | 0.8708 (0.0029) | 0.8653 (0.0031) |
| splice | 0.7475 (0.0010) | 0.9363 (0.0016) | 0.9314 (0.0022) | 0.9264 (0.0024) | 0.7476 (0.0010) | 0.9364 (0.0019) | 0.9316 (0.0018) | 0.9261 (0.0023) |
| **mean** | 0.8178 | 0.8978 | 0.8728 | 0.8723 | 0.8361 | 0.8989 | 0.8860 | 0.8860 |

### MCC in the order of the file minus MCC in random orders

Mean over the repetitions of the decision set.

| dataset | all_cases, 0 | all_cases, 1 | all_cases, 5 | all_cases, 20 | same_class, 0 | same_class, 1 | same_class, 5 | same_class, 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adult | +0.0000 | -0.0063 | -0.0076 | -0.0062 | +0.0000 | -0.0040 | +0.0066 | +0.0045 |
| breast | +0.0000 | -0.0014 | -0.0021 | -0.0005 | +0.0000 | -0.0030 | -0.0025 | -0.0058 |
| heart | +0.0000 | -0.0128 | +0.0049 | -0.0010 | +0.0000 | -0.0220 | -0.0025 | -0.0035 |
| mushrooms | +0.0000 | -0.1823 | -0.1702 | +0.0001 | +0.0000 | -0.1829 | -0.1709 | +0.0000 |
| phishing | +0.0000 | -0.0220 | -0.0165 | -0.0237 | +0.0000 | -0.0182 | -0.0190 | -0.0281 |
| skin | +0.0000 | -0.0157 | -0.0426 | -0.0569 | +0.0000 | -0.0378 | -0.0184 | -0.0202 |
| splice | +0.0000 | -0.0015 | -0.0072 | -0.0051 | +0.0000 | -0.0008 | -0.0073 | -0.0049 |
