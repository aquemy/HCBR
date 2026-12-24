"""Made-up cases that each break one assumption, with the rule that labels them known.

A case is a set of features. ``problems(family, seed)`` yields the conditions of a family for one
seed. Within a family every condition is a view of the same sample, so that two conditions can be
compared seed by seed.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

#: Features of the base problem: the first ``SIGNAL`` decide the label, the others never do.
FEATURES = 200
SIGNAL = 20
#: How often a case holds a feature that decides the label, and one that does not.
P_SIGNAL = 0.3
P_NOISE = 0.1

CUTS = (-3, -1, 0, 1, 3)
FLIPS = (0.0, 0.05, 0.1, 0.2, 0.3)
ORDERS = ("shuffled", "negatives_first", "positives_first")
DIMENSION_P_NOISE = 0.05
NOISE_COPIES = (0, 1, 5, 20, 100)
SIGNAL_COPIES = (5, 20, 100)
FAMILIES = ("cut", "xor", "label_noise", "order", "dimension", "copies")


@dataclass(frozen=True)
class Sizes:
    """Hold how many cases a problem has.

    ``train`` and ``test``: cases to learn from and cases to answer, in every family but
    ``dimension``, which has its own and a list of feature counts.
    """

    train: int
    test: int
    dimension_train: int
    dimension_test: int
    dimensions: tuple[int, ...]


#: The sizes of the protocol, and small ones to test the code with.
FULL = Sizes(2000, 10000, 500, 2000, (100, 1000, 10000, 100000))
SMALL = Sizes(300, 400, 100, 200, (100, 1000))


@dataclass(frozen=True)
class Problem:
    """One condition of a family: cases to learn from, cases to answer, and their labels.

    ``train_labels`` are the labels the methods see; ``test_labels`` always follow the rule.
    """

    family: str
    condition: str
    train: sp.csr_array
    train_labels: npt.NDArray[np.int8]
    test: sp.csr_array
    test_labels: npt.NDArray[np.int8]


def _generator(family: str, seed: int) -> np.random.Generator:
    return np.random.default_rng([FAMILIES.index(family), seed])


def _sets(present: npt.NDArray[np.bool_]) -> sp.csr_array:
    """One feature per column that is set."""
    return sp.csr_array(present.astype(np.float64))


def _table(present: npt.NDArray[np.bool_]) -> sp.csr_array:
    """Give two features per column, one for "absent" and one for "present".

    Every case then has as many features as there are columns, which is what a table of
    categories gives.
    """
    n, d = present.shape
    columns = 2 * np.arange(d)[None, :] + present
    indptr = np.arange(0, n * d + 1, d)
    return sp.csr_array((np.ones(n * d), columns.ravel(), indptr), shape=(n, 2 * d))


def score(present: npt.NDArray[np.bool_]) -> npt.NDArray[np.int64]:
    """Apply the base rule: the first half of the signal features count +1, the second half -1."""
    half = SIGNAL // 2
    positive: npt.NDArray[np.int64] = present[:, :half].sum(axis=1)
    negative: npt.NDArray[np.int64] = present[:, half:SIGNAL].sum(axis=1)
    return positive - negative


def _base(rng: np.random.Generator, n: int, features: int = FEATURES) -> npt.NDArray[np.bool_]:
    present = rng.random((n, features)) < P_NOISE
    present[:, :SIGNAL] = rng.random((n, SIGNAL)) < P_SIGNAL
    return present


def _labels(values: npt.NDArray[np.bool_]) -> npt.NDArray[np.int8]:
    return values.astype(np.int8)


def _cut(seed: int, sizes: Sizes) -> Iterator[Problem]:
    """Label by "score above ``t``".

    Away from 0 the rule needs a constant term, and the classes are unbalanced. In the table
    encoding the "absent" features can carry that term.
    """
    rng = _generator("cut", seed)
    train, test = _base(rng, sizes.train), _base(rng, sizes.test)
    for t in CUTS:
        for encoding, encode in (("set", _sets), ("table", _table)):
            yield Problem(
                "cut",
                f"t={t},encoding={encoding}",
                encode(train),
                _labels(score(train) > t),
                encode(test),
                _labels(score(test) > t),
            )


def _xor(seed: int, sizes: Sizes) -> Iterator[Problem]:
    """Label by "exactly one of two features": no sum of feature weights expresses it."""
    rng = _generator("xor", seed)
    samples = []
    for n in (sizes.train, sizes.test):
        present = rng.random((n, FEATURES)) < P_NOISE
        present[:, :2] = rng.random((n, 2)) < 0.5
        samples.append(present)
    train, test = samples
    for encoding, encode in (("set", _sets), ("table", _table)):
        yield Problem(
            "xor",
            f"encoding={encoding}",
            encode(train),
            _labels(train[:, 0] ^ train[:, 1]),
            encode(test),
            _labels(test[:, 0] ^ test[:, 1]),
        )


def _label_noise(seed: int, sizes: Sizes) -> Iterator[Problem]:
    """Flip a share of the training labels; the cases to answer keep the true label.

    The cases flipped at a rate are flipped at every higher rate.
    """
    rng = _generator("label_noise", seed)
    train, test = _base(rng, sizes.train), _base(rng, sizes.test)
    draw = rng.random(sizes.train)
    truth = score(train) > 0
    for rate in FLIPS:
        yield Problem(
            "label_noise",
            f"flipped={rate}",
            _sets(train),
            _labels(truth ^ (draw < rate)),
            _sets(test),
            _labels(score(test) > 0),
        )


def _order(seed: int, sizes: Sizes) -> Iterator[Problem]:
    """Give the same cases to the method in three orders."""
    rng = _generator("order", seed)
    train, test = _base(rng, sizes.train), _base(rng, sizes.test)
    truth = score(train) > 0
    for order in ORDERS:
        if order == "shuffled":
            rows = np.arange(sizes.train)
        else:
            rows = np.argsort(truth if order == "negatives_first" else ~truth, kind="stable")
        yield Problem(
            "order",
            f"order={order}",
            _sets(train[rows]),
            _labels(truth[rows]),
            _sets(test),
            _labels(score(test) > 0),
        )


def _sparse_noise(rng: np.random.Generator, n: int, width: int) -> sp.csr_array:
    """``n`` rows of ``width`` independent features, each present with ``DIMENSION_P_NOISE``."""
    sizes = rng.binomial(width, DIMENSION_P_NOISE, size=n)
    indices = np.concatenate(
        [np.sort(rng.choice(width, size=int(size), replace=False)) for size in sizes]
    )
    indptr = np.concatenate([[0], np.cumsum(sizes)])
    return sp.csr_array((np.ones(len(indices)), indices, indptr), shape=(n, width))


def _dimension(seed: int, sizes: Sizes) -> Iterator[Problem]:
    """Take few cases and more and more features that decide nothing.

    A smaller dimension keeps the first columns of the largest one.
    """
    rng = _generator("dimension", seed)
    samples = []
    for n in (sizes.dimension_train, sizes.dimension_test):
        signal = rng.random((n, SIGNAL)) < P_SIGNAL
        noise = _sparse_noise(rng, n, max(sizes.dimensions) - SIGNAL)
        samples.append((signal, noise))
    (train_signal, train_noise), (test_signal, test_noise) = samples
    for d in sizes.dimensions:
        yield Problem(
            "dimension",
            f"features={d}",
            sp.csr_array(sp.hstack([_sets(train_signal), train_noise[:, : d - SIGNAL]])),
            _labels(score(train_signal) > 0),
            sp.csr_array(sp.hstack([_sets(test_signal), test_noise[:, : d - SIGNAL]])),
            _labels(score(test_signal) > 0),
        )


def _with_block(
    present: npt.NDArray[np.bool_], member: npt.NDArray[np.bool_], copies: int
) -> sp.csr_array:
    block = np.repeat(member[:, None], copies, axis=1)
    return _sets(np.hstack([present, block]))


def _copies(seed: int, sizes: Sizes) -> Iterator[Problem]:
    """Write one feature several times.

    ``noise``: a feature that decides nothing, present in half of the cases. ``signal``: more
    copies of the first feature that decides the label. A method that weighs features is
    expected not to care how often one is written.
    """
    rng = _generator("copies", seed)
    train, test = _base(rng, sizes.train), _base(rng, sizes.test)
    train_member = rng.random(sizes.train) < 0.5
    test_member = rng.random(sizes.test) < 0.5
    train_labels, test_labels = _labels(score(train) > 0), _labels(score(test) > 0)
    for copies in NOISE_COPIES:
        yield Problem(
            "copies",
            f"kind=noise,copies={copies}",
            _with_block(train, train_member, copies),
            train_labels,
            _with_block(test, test_member, copies),
            test_labels,
        )
    for copies in SIGNAL_COPIES:
        yield Problem(
            "copies",
            f"kind=signal,copies={copies}",
            _with_block(train, train[:, 0], copies),
            train_labels,
            _with_block(test, test[:, 0], copies),
            test_labels,
        )


_FAMILY = {
    "cut": _cut,
    "xor": _xor,
    "label_noise": _label_noise,
    "order": _order,
    "dimension": _dimension,
    "copies": _copies,
}


def problems(family: str, seed: int, sizes: Sizes = FULL) -> Iterator[Problem]:
    """Yield the conditions of a family for one seed, in the order of the protocol."""
    return _FAMILY[family](seed, sizes)


def conditions(family: str, sizes: Sizes = FULL) -> list[str]:
    """Return the names of the conditions of a family, in the order ``problems`` yields them."""
    if family == "cut":
        return [f"t={t},encoding={e}" for t in CUTS for e in ("set", "table")]
    if family == "xor":
        return ["encoding=set", "encoding=table"]
    if family == "label_noise":
        return [f"flipped={rate}" for rate in FLIPS]
    if family == "order":
        return [f"order={order}" for order in ORDERS]
    if family == "dimension":
        return [f"features={d}" for d in sizes.dimensions]
    if family == "copies":
        return [f"kind=noise,copies={c}" for c in NOISE_COPIES] + [
            f"kind=signal,copies={c}" for c in SIGNAL_COPIES
        ]
    raise ValueError(f"unknown family {family!r}")
