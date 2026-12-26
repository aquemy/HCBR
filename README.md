# HCBR: Hypergraph Case-Based Reasoning

A binary classifier for unstructured feature spaces. Each training case is a hyperedge over the
features that describe it; the intersections of the hyperedges partition the feature space, and the
support for each class is a convex combination over the elements of that partition.

## Requirements

- CMake 3.25 or later
- A C++23 compiler: GCC 14, Clang 19 or Apple clang 16, or later

The test framework and the command-line parser are downloaded at pinned versions during
configuration. There is nothing else to install.

## Build and test

```
cmake --workflow --preset dev        # configure, build, run the tests
cmake --workflow --preset release    # the same, optimised
cmake --workflow --preset asan-ubsan # under AddressSanitizer and UndefinedBehaviorSanitizer
cmake --workflow --preset tsan       # under ThreadSanitizer
```

Each preset builds into `build/<preset>`; `cmake --list-presets` shows them all.

## Python

```
pip install .
```

builds the package from a checkout (a C++23 compiler and CMake are needed; the other build tools
are fetched). It requires Python 3.12 or later, NumPy, SciPy and scikit-learn, on Linux or macOS.

`HCBRClassifier` is a scikit-learn estimator: it works with pipelines, cross-validation and
`clone`, and can be pickled.

```python
>>> from hcbr import HCBRClassifier
>>> X = [["sunny", "hot"], ["sunny", "mild"], ["rain", "mild"], ["rain", "cool"]]
>>> y = ["stay", "stay", "go", "go"]
>>> model = HCBRClassifier(random_state=0).fit(X, y)
>>> model.predict([["rain", "hot"], ["sunny", "cool"]])
array(['go', 'stay'], dtype='<U4')
```

A row is read as a set of features, in one of two ways:

- **values** (arrays, lists and data frames): one feature per (column, value). Numbers, text and
  other values are all categories; a missing value (NaN or None) gives no feature; a value never
  seen in training is a feature the model knows nothing about. `n_bins` cuts columns of numbers
  with many distinct values into intervals. `FeatureSetEncoder` is the transformer that does this.
- **pattern** (sparse matrices): the features of a row are its columns with a non-zero entry.

There is no `predict_proba`: the support is not a probability. `decision_function` returns the
support, positive toward `classes_[1]`. `n_jobs` sets the number of threads prediction runs on;
the answers do not depend on it.

`explain` says what a prediction is made of:

```python
>>> print(model.explain([["rain", "hot"]])[0])
predicted 'go' (constraint_met)
support -0.166667  (toward 'stay': 0.0555556, toward 'go': 0.222222)
2 features, 0 unknown to the model, 2 elements met

contribution   weight  in 'stay'    in 'go'  features
   -0.222222   0.5000          0          2  x0='rain'
  +0.0555556   0.5000          1          0  x1='hot'

nearest training cases (share of this case they have in common)
  row 0        'stay'       0.5000
  row 2        'go'         0.5000
  row 3        'go'         0.5000
```

Each line is one element of the partition: its contribution to the support, the share of the case
it makes up, how many training cases of each class contain it, and the features it is made of.
The same data is available as objects (`Explanation`, `Contribution`, `Neighbor`).

For research use, the fitted model is exposed without copies: `model.model_` holds the partition
and the strengths as read-only NumPy views of the C++ memory (`mu_0`, `mu_1`, `feature_map`,
`case_elements_indptr`, ...), and `model.weights_` and `model.strengths_` give the matrix form
of the paper, with `weights_ @ (strengths_[1] - strengths_[0])` the support of the training cases.

Training follows the algorithm of the paper and is not guaranteed to converge or to help: see the
notes in the docstring of `HCBRClassifier`, and compare `epochs=0` with your setting on held-out
data.

To work on the package: `uv sync --group dev` builds the extension and installs the tools, then
`uv run pytest`, `uv run ruff check python` and `uv run mypy`.

## The `hcbr` command

The `release` preset builds the command at `build/release/apps/hcbr`.

A case is one line of feature ids (non-negative integers, strictly increasing, separated by
blanks); its label is the same line of a second file, `0`/`1` or `-1`/`+1`.

```
$ cat cases.txt
0 1 2 3 4 9 10
3 4 8 9 10 11 12 13
2 3 4 5 6 7 8
$ cat labels.txt
1
0
1
```

```
hcbr fit      --cases cases.txt --labels labels.txt --model model.hcbr
hcbr predict  --model model.hcbr --cases new.txt              # one answer per line
hcbr predict  --model model.hcbr --cases new.txt --scores     # with the support behind each
hcbr evaluate --model model.hcbr --cases test.txt --labels test_labels.txt
hcbr explain  --model model.hcbr --cases new.txt --case 0     # what an answer is made of
hcbr info     --model model.hcbr
```

`explain` lists the elements of the partition the case meets, each with its share of the case, the
number of training cases of each class that contain it and its contribution to the support, and
the training cases that have the most in common with the case:

```
$ hcbr explain --model model.hcbr --cases cases.txt --case 1
case 1: predicted 0 (constraint_met)
support -0.0945769  (toward 1: 0.169508, toward 0: 0.264085)
8 features, 0 unknown to the model, 4 elements met

contribution   weight    cases 1    cases 0  features
  -0.0713028   0.3750          0          1  11 12 13
   -0.020451   0.2500          1          1  9 10
 -0.00431694   0.1250          1          1  8
 +0.00149381   0.2500          2          1  3 4

nearest training cases (share of this case they have in common)
  case 1        label 0  1.0000
  case 0        label 1  0.5000
  case 2        label 1  0.3750
```

`evaluate`, `explain` and `info` take `--json`. `fit` takes the options of training (`--policy`,
`--epochs`, `--order`, `--seed`); `predict`, `evaluate` and `explain` take the hyper-parameters of
the decision rule. `predict` and `evaluate` take `--threads`; the answers are the same on any
number of threads. `hcbr <command> --help` lists the options with their defaults.

The command exits with 0 on success, 1 when it could not do what was asked (the message on the
standard error names the file and the line where there is one) and 2 when the command line itself
is wrong.

A model file is self-contained and the same on every platform; fitting the same cases with the
same options always writes the same bytes. Its layout is documented in `include/hcbr/model_io.hpp`.

## Where the defaults come from

`HCBRClassifier` sums an element's strength over every case that contains it
(`support_policy="all_cases"`) and trains for one pass (`epochs=1`). Both defaults were picked by
a study whose rule was fixed before it was run: repeated stratified 10-fold cross-validation on
seven public datasets, eight settings, 44,800 fits. In short: neither support policy is preferred
to the other, one pass of training helps on all seven datasets, more passes help on some and
hurt on others, and the order of the training cases matters as much as either setting.

The protocol, the raw counts, the report and what the results do and do not allow one to say are
in [`experiments/support_policy`](experiments/support_policy/README.md).

## How it compares

A second study sets `HCBRClassifier` against naive Bayes, logistic regression, a random forest
and LightGBM on the 30 binary datasets of TabArena-v0.1, and against problems made up to break
one assumption each, with ten predictions written before the run. In short: on these datasets
HCBR is behind logistic regression fitted on the very sets of features it reads (28 datasets of
30) and behind LightGBM (23 of 30); it cannot learn an exclusive or, as no model that sums one
weight per feature can; one pass of training helps on clean labels and hurts on noisy ones; and
on a made-up problem with far more features than cases it stays accurate where naive Bayes and
logistic regression do not.

The protocol, the raw lines, the report and what the results do and do not allow one to say are
in [`experiments/stress`](experiments/stress/README.md).

A third study asks what the missing interactions are worth. It keeps the cells HCBR reads and
replaces the sum of one weight per cell by a read of the stored cases that can use pairs, triples
or all the sets of cells two cases share, with eighteen predictions written before the run. In
short: with ordered cells and at most 3,000 stored cases, allowing pairs adds 0.020 AUC on the
seven datasets where boosted trees were clearly ahead of a linear model, about what tuned trees
gain from interactions on the same rows, and higher orders add little. That read is ahead of
tuned LightGBM on the 10 datasets with at most 3,000 training rows and behind it, fitted on all
the rows, on each of the 20 larger ones. A vote over the stored cases that fits no strength is
0.040 above HCBR and stays behind logistic regression and the trees.

The protocol, the raw lines, the report and what the results do and do not allow one to say are
in [`experiments/order_ladder`](experiments/order_ladder/README.md).

## Data

The repository holds no dataset. `data/manifest.toml` lists seven public ones (adult, breast,
heart, mushrooms, phishing, skin, splice) with, for each, where it comes from, its licence, its
size and its SHA-256; `tools/fetch_data.py` downloads them into `data/` and keeps a file only if
it matches:

```
python tools/fetch_data.py              # every dataset
python tools/fetch_data.py adult skin   # some
python tools/fetch_data.py --check      # verify what is there, download nothing
```

The same file is a module: `fetch_data.load("adult")` reads a dataset as a table of text cells
and 0/1 labels, ready for `HCBRClassifier`. How each file is laid out (which label is the positive
class, which columns to skip, what marks a missing value) is written in the manifest, not in code.

## Performance

Every stage takes time proportional to the total number of features over the cases: building the
partition, computing the strengths, an epoch of training, classifying a case. Finding the training
cases nearest to a case takes time proportional to the lists of cases of the elements it meets.

Prediction and the strengths run on several threads when asked (`--threads`, `n_jobs`, the
`threads` argument of the C++ functions); building the partition and training are sequential by
nature. Models and answers are the same to the last bit whatever the number of threads.

`hcbr_bench`, built by the `release` preset, times each stage on a dataset or on generated cases:

```
build/release/bench/hcbr_bench --cases cases.txt --labels labels.txt
build/release/bench/hcbr_bench --generate table --rows 1000000 --threads 1,8
build/release/bench/hcbr_bench --generate chain --rows 100000,200000,400000   # the largest partitions
```

For a generated table of one million cases of 14 features (14 million features in all), on an
Apple M4 Max, best of five runs:

| Stage | 1 thread | 8 threads |
|---|---|---|
| partition | 49 ms | |
| strengths | 44 ms | 7.7 ms |
| training, one epoch | 17 ms | |
| fit, in all | 115 ms | 77 ms |
| predict, one million cases | 39 ms | 7.6 ms |
| nearest training cases, per case | 0.60 ms | |

## Contributing

Run `pre-commit install` once: formatting and file hygiene are then checked on every commit. The
`tidy` preset runs clang-tidy on the library, its tests and the benchmark program. The `fuzz` preset (Clang with libFuzzer)
builds one fuzz target per function that reads untrusted bytes; seeds are in `fuzz/corpus`.

# Publications

To cite this work, see [CITATION.cff](CITATION.cff).

- **Binary classification in unstructured space with hypergraph case-based reasoning**, Alexandre Quemy, Information Systems 85, 92-113, 2019. [doi:10.1016/j.is.2019.03.005](https://doi.org/10.1016/j.is.2019.03.005)
- **Binary Classification With Hypergraph Case-Based Reasoning**, Alexandre Quemy, DOLAP 2018, CEUR Workshop Proceedings 2062. [[pdf]](https://ceur-ws.org/Vol-2062/paper06.pdf)
- **Predicting Justice decisions with Hypergraph Case-Based Reasoning**, To appear, Alexandre Quemy
