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
the decision rule. `hcbr <command> --help` lists them with their defaults.

The command exits with 0 on success, 1 when it could not do what was asked (the message on the
standard error names the file and the line where there is one) and 2 when the command line itself
is wrong.

A model file is self-contained and the same on every platform; fitting the same cases with the
same options always writes the same bytes. Its layout is documented in `include/hcbr/model_io.hpp`.

## Contributing

Run `pre-commit install` once: formatting and file hygiene are then checked on every commit. The
`tidy` preset runs clang-tidy on the library and its tests. The `fuzz` preset (Clang with libFuzzer)
builds one fuzz target per function that reads untrusted bytes; seeds are in `fuzz/corpus`.

# Publications

- **Binary Classification With Hypergraph Case-Based Reasoning**, DOLAP 2018, Alexandre Quemy [[pdf]](http://ceur-ws.org/Vol-2062/paper06.pdf)
- **Binary Classification In Unstructured Space With Hypergraph Case-Based Reasoning**, submitted to Information Systems, Alexandre Quemy
- **Predicting Justice decisions with Hypergraph Case-Based Reasoning**, To appear, Alexandre Quemy
