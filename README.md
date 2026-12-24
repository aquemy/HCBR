# HCBR: Hypergraph Case-Based Reasoning

A binary classifier for unstructured feature spaces. Each training case is a hyperedge over the
features that describe it; the intersections of the hyperedges partition the feature space, and the
support for each class is a convex combination over the elements of that partition.

## Requirements

- CMake 3.25 or later
- A C++23 compiler: GCC 14, Clang 19 or Apple clang 16, or later

The test framework is downloaded at a pinned version during configuration. There is nothing else
to install.

## Build and test

```
cmake --workflow --preset dev        # configure, build, run the tests
cmake --workflow --preset release    # the same, optimised
cmake --workflow --preset asan-ubsan # under AddressSanitizer and UndefinedBehaviorSanitizer
cmake --workflow --preset tsan       # under ThreadSanitizer
```

Each preset builds into `build/<preset>`; `cmake --list-presets` shows them all.

## Contributing

Run `pre-commit install` once: formatting and file hygiene are then checked on every commit. The
`tidy` preset runs clang-tidy on the library and its tests. The `fuzz` preset (Clang with libFuzzer)
builds one fuzz target per function that reads untrusted bytes; seeds are in `fuzz/corpus`.

# Publications

- **Binary Classification With Hypergraph Case-Based Reasoning**, DOLAP 2018, Alexandre Quemy [[pdf]](http://ceur-ws.org/Vol-2062/paper06.pdf)
- **Binary Classification In Unstructured Space With Hypergraph Case-Based Reasoning**, submitted to Information Systems, Alexandre Quemy
- **Predicting Justice decisions with Hypergraph Case-Based Reasoning**, To appear, Alexandre Quemy
