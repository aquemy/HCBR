# Changelog

Notable changes, by version. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Library** `hcbr` (C++23): validated case sets, the partition of the features into elements by
  refinement, intrinsic strengths under two support policies (`all_cases`, `same_class`), the
  training algorithm, the decision rule with its thresholds and its fallback for cases the model
  knows too little about, explanations (the contribution of each element, the nearest training
  cases), confusion counts and the Matthews correlation coefficient. Every stage takes time
  proportional to the size of its input. The model follows the definitions of the Information
  Systems article ([doi:10.1016/j.is.2019.03.005](https://doi.org/10.1016/j.is.2019.03.005)):
  the weight of an element in a case is `|x ∩ e| / |x|`, and both decision rules are available.
- **Command** `hcbr`: `fit`, `predict`, `evaluate`, `explain`, `info`, with a versioned model file
  whose loader validates what it reads.
- **Python package** `hcbr`: `HCBRClassifier`, a scikit-learn estimator that passes scikit-learn's
  estimator checks; `FeatureSetEncoder`, which turns a table into sets of features; explanations
  as Python objects; read-only views of the partition, the weights and the strengths as NumPy and
  SciPy arrays. Wheels use the stable ABI of Python 3.12.
- **Threads**: batch prediction and the strength computation use the cores they are given
  (`--threads`, `n_jobs`). Models, model files and answers are identical on any number of threads.
- **Benchmark program** `hcbr_bench`, which times every stage on a dataset or on generated cases.
- **Datasets by manifest**: `data/manifest.toml` and `tools/fetch_data.py` fetch seven public
  datasets and verify their size and SHA-256.
- **Study** of the default support policy and of the default number of epochs, with its protocol
  fixed before the run (`experiments/support_policy`).
- **Stress benchmark** against naive Bayes, logistic regression, a random forest and LightGBM on
  the 30 binary datasets of TabArena-v0.1 and on six families of made-up problems, with its
  protocol and ten predictions fixed before the run (`experiments/stress`).
- **Order-ladder study** of reads of the stored cases that use pairs, triples or all the sets of
  cells two cases share, against logistic regression, LightGBM (default, tuned, and with trees of
  one split) and CatBoost on the same 30 datasets, with its protocol and eighteen predictions
  fixed before the run (`experiments/order_ladder`).
- Build presets (`dev`, `release`, `asan-ubsan`, `tsan`, `coverage`, `fuzz`, `tidy`), unit,
  property and differential tests, two fuzz targets, formatting, static analysis and continuous
  integration on Linux (GCC 14 and 15, Clang 22) and macOS.

### Changed

- Requirements: a C++23 compiler (GCC 14, Clang 19 or Apple Clang 16 at least), CMake 3.25,
  Python 3.12 for the package.

### Removed

- **Breaking:** the datasets, experiment outputs, processing and plotting scripts and parameter
  files are no longer in the tree. Datasets are fetched with `tools/fetch_data.py`; the rest
  stays in the history.
