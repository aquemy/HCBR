"""Votes of stored cases, each weighted by a function of what it shares with the case to answer.

A case is a set of cells. For a case to answer and a stored case, ``k`` is the number of cells
they share: the *level* of the stored case. A stored case of class 1 adds ``phi(k)`` to ``V1``,
one of class 0 adds it to ``V0``, and the score of the case to answer is ``log V1 - log V0``.

Two cases that share ``k`` cells share ``C(k, d)`` sets of ``d`` cells, so the shape of ``phi``
sets the order of the interactions a vote can express:

    kv1   phi(k) = C(k, 1) = k                      sums over single cells, as HCBR does today
    kv2   phi(k) = C(k, 1) + rho C(k, 2)            and pairs of cells
    kv3   phi(k) = ... + rho^2 C(k, 3)              and triples
    kvA   phi(k) = sum over d of rho^(d-1) C(k, d)  every order: ((1 + rho)^k - 1) / rho

At ``rho = 0`` each of them is ``kv1``. ``knn`` is the plain rival: the share of class 1 among
the stored cases that share the most cells.

A vote depends on the levels only through how many stored cases of each class sit at each
level, so one count per case to answer serves every profile and every ``rho``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from scipy.special import gammaln, logsumexp

Levels = npt.NDArray[np.int64]
Floats = npt.NDArray[np.float64]

#: What a profile chooses its ``rho`` among, from the simplest.
RHOS = (
    0.0,
    1e-5,
    3e-5,
    1e-4,
    3e-4,
    1e-3,
    3e-3,
    1e-2,
    3e-2,
    0.1,
    0.3,
    1.0,
    3.0,
    10.0,
    30.0,
    100.0,
)
#: What ``knn`` chooses its number of neighbours among.
NEIGHBOURS = (1, 3, 10, 30, 100, 300, 1000, 3000)
#: The highest order of each profile; None for every order.
ORDERS: dict[str, int | None] = {"kv1": 1, "kv2": 2, "kv3": 3, "kvA": None}
PROFILES = (*ORDERS, "knn")
#: A profile whose logarithm spans more than this over the levels of a batch is summed around
#: the top level of each case, where a plain sum would underflow.
PLAIN_SPAN = 600.0
#: Stored cases whose weight is this far below that of the top level of a case, in logarithm
#: and once their number is counted in, add less than the rounding of the sum: left out.
NEGLIGIBLE = 40.0
#: The logarithm of the vote of a class none of whose stored cases shares a cell. Every vote
#: that is not empty is at least 1, so its logarithm is above this.
EMPTY = -1000.0
#: Decimals a score of a vote is rounded to.
DECIMALS = 9
#: Cells a column is worth in the thermometer families.
TOP = 15
#: The largest weight of a column or of a feature.
HEAVIEST = 4
#: Bits of each of the three counts kept in one integer.
_BITS = 21
_MASK = (1 << _BITS) - 1
#: Elements of the table of levels of one batch; small enough to stay in the cache.
BLOCK = 1 << 17


def order_weights(orders: int, rho: float) -> Floats:
    """Return how much a shared set of ``d`` cells counts, for ``d`` from 1 to ``orders``.

    This is the one modelling choice of the profiles: how fast the higher orders are shrunk.
    Here each order counts ``rho`` times the one below, so a single number moves a vote from
    sums over single cells (``rho = 0``) to every order.
    """
    weights: Floats = float(rho) ** np.arange(orders, dtype=np.float64)
    return weights


def log_profile(order: int | None, rho: float, top: int) -> Floats:
    """Return ``log phi(k)`` for ``k`` from 0 to ``top``; minus infinity where ``phi`` is 0.

    ``order``: the highest order counted, or None for every order, which has a closed form for
    the weights of ``order_weights``.
    """
    k = np.arange(top + 1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        if order is None:
            if rho == 0.0:
                return np.log(k)
            x = k * np.log1p(rho)
            # log(expm1(x)) written so that a large x does not overflow
            result: Floats = x + np.log(-np.expm1(-x)) - np.log(rho)
            result[0] = -np.inf
            return result
        d = np.arange(1, order + 1, dtype=np.float64)[:, None]
        shared = gammaln(k + 1)[None, :] - gammaln(d + 1) - gammaln(np.maximum(k - d, 0) + 1)
        shared = np.where(k[None, :] >= d, shared, -np.inf)  # C(k, d) = 0 when k < d
        weights = np.log(order_weights(order, rho))[:, None]
        summed: Floats = logsumexp(shared + weights, axis=0)
        return summed


@dataclass(frozen=True)
class Setting:
    """One setting of one profile: the profile, the setting as it is recorded, and its value."""

    profile: str
    choice: str
    value: float


def settings() -> list[Setting]:
    """Return every setting of every profile, each profile from its simplest setting."""
    result = [Setting("kv1", "", 0.0)]
    result += [
        Setting(profile, f"rho={rho!r}", rho) for profile in ("kv2", "kv3", "kvA") for rho in RHOS
    ]
    result += [Setting("knn", f"k={k}", float(k)) for k in NEIGHBOURS]
    return result


class Profiles:
    """The logarithm of the profile of each setting at every level, extended as needed."""

    def __init__(self, chosen: list[Setting]) -> None:
        self.settings = chosen
        self.votes = [j for j, s in enumerate(chosen) if s.profile != "knn"]
        self.neighbours = [j for j, s in enumerate(chosen) if s.profile == "knn"]
        self._top = -1
        self._table: Floats = np.zeros((len(self.votes), 0))

    def up_to(self, top: int) -> Floats:
        """Return ``log phi(k)`` of each vote, one row a vote, for ``k`` from 0 to ``top``."""
        if top > self._top:
            self._top = max(top, 2 * self._top, 64)
            self._table = np.array(
                [
                    log_profile(ORDERS[self.settings[j].profile], self.settings[j].value, self._top)
                    for j in self.votes
                ]
            ).reshape(len(self.votes), self._top + 1)
        return self._table[:, : top + 1]


def counts(
    level: Levels, classes: npt.NDArray[np.int8], skip: npt.NDArray[np.int64] | None
) -> tuple[Floats, int]:
    """Count, for each case to answer, the stored cases of each class at each level.

    ``level[r, i]``: the level of stored case ``i`` for case ``r``. ``skip[r]``: a stored case
    not to count for case ``r``, which is how a stored case is answered without itself.
    Returns the counts, of shape (cases, 2, levels), and the level of their first column.
    """
    rows = level.shape[0]
    low = int(level.min())
    width = int(level.max()) - low + 1
    slot = classes.astype(np.int64)[None, :] + 2 * np.arange(rows, dtype=np.int64)[:, None]
    flat = (level - low) + width * slot
    counted = np.bincount(flat.ravel(), minlength=2 * width * rows).reshape(rows, 2, width)
    if skip is not None:
        at = np.arange(rows)
        counted[at, classes[skip], level[at, skip] - low] -= 1
    return counted.astype(np.float64), low


def _log_votes(counted: Floats, profiles: Floats) -> Floats:
    """Return the logarithm of the vote of each class: shape (cases, 2, votes).

    ``counted``: shape (cases, 2, levels). ``profiles``: ``log phi`` at those levels, one row a
    vote. Minus infinity for a class none of whose stored cases has a weight. No sum overflows:
    each is taken relative to its largest weight.
    """
    rows, _, levels = counted.shape
    result = np.full((rows, 2, profiles.shape[0]), -np.inf)
    finite = np.isfinite(profiles)
    highest = np.where(finite, profiles, -np.inf).max(axis=1, initial=-np.inf)
    lowest = np.where(finite, profiles, np.inf).min(axis=1, initial=np.inf)
    usable = np.isfinite(highest)
    plain = usable.copy()
    plain[usable] = highest[usable] - lowest[usable] <= PLAIN_SPAN

    with np.errstate(divide="ignore"):
        if plain.any():
            weight = np.exp(
                np.where(finite[plain], profiles[plain] - highest[plain, None], -np.inf)
            )
            result[:, :, plain] = np.log(counted @ weight.T) + highest[plain]
        at_row = np.arange(rows)[:, None]
        most = float(counted.sum(axis=2).max(initial=0.0))
        for j in np.flatnonzero(usable & ~plain):
            # The profile rises by at least ``rise`` a level, so the stored cases more than
            # ``window`` levels below the top of a class add less than the rounding of its sum.
            profile = profiles[j]
            rise = float(np.diff(profile[finite[j]]).min())
            window = levels
            if rise > 0:
                window = min(levels, int(np.ceil((NEGLIGIBLE + np.log(most + 1.0)) / rise)) + 1)
            for c in (0, 1):
                held = (counted[:, c, :] > 0) & finite[j][None, :]
                has = held.any(axis=1)
                top = levels - 1 - np.argmax(held[:, ::-1], axis=1)  # the top level of the class
                at = top[:, None] - np.arange(window)[None, :]
                inside = (at >= 0) & has[:, None]
                at = np.maximum(at, 0)
                inside &= finite[j][at]
                reference = np.where(has, profile[top], 0.0)
                gap = np.where(inside, profile[at], -np.inf) - reference[:, None]
                total = (counted[at_row, c, at] * np.exp(gap)).sum(axis=1)
                result[:, c, j] = np.where(has, reference + np.log(total), -np.inf)
    return result


def _neighbour_scores(counted: Floats, neighbours: int, back: Floats | None = None) -> Floats:
    """Return the share of class 1 among the ``neighbours`` stored cases of the highest levels.

    The stored cases of the last level taken count for the share of them that is needed. A case
    to answer with fewer stored cases than ``neighbours`` takes them all. ``back``, of shape
    (cases, 2): what the neighbours of each class count for, when the case is a stored case
    answered without itself.
    """
    total = counted.sum(axis=1)
    above = np.cumsum(total[:, ::-1], axis=1)[:, ::-1]  # stored cases at this level or higher
    positive = np.cumsum(counted[:, 1, ::-1], axis=1)[:, ::-1]
    wanted = np.minimum(float(neighbours), above[:, 0])
    last = np.maximum((above >= wanted[:, None]).sum(axis=1) - 1, 0)  # the last level taken
    rows = np.arange(counted.shape[0])
    zeros = np.zeros((len(rows), 1))
    higher = np.concatenate([above, zeros], axis=1)[rows, last + 1]
    higher_positive = np.concatenate([positive, zeros], axis=1)[rows, last + 1]
    here = total[rows, last]
    part = np.divide(wanted - higher, here, out=np.zeros(len(rows)), where=here > 0)
    ones = higher_positive + part * counted[rows, 1, last]
    zeros_ = wanted - ones
    if back is not None:
        ones, zeros_ = ones * back[:, 1], zeros_ * back[:, 0]
    both = ones + zeros_
    share = np.divide(ones, both, out=np.full(len(rows), 0.5), where=both > 0)
    # Rounded: scaled back, two cases with the same neighbours differ in the last digits.
    result: Floats = np.round(share, DECIMALS)
    return result


def scores(
    level: Levels,
    classes: npt.NDArray[np.int8],
    profiles: Profiles,
    skip: npt.NDArray[np.int64] | None = None,
) -> Floats:
    """Score cases to answer with every setting; returns shape (cases, settings).

    A vote scores ``log V1 - log V0``, to be compared with 0. A class none of whose stored cases
    shares a cell with the case to answer votes ``exp(EMPTY)`` times its number of stored cases
    plus one: a case that shares nothing with any stored case gets the odds of the classes.
    ``knn`` scores a share of class 1, to be compared with one half.

    With ``skip``, case ``r`` is the stored case ``skip[r]`` and is answered by the others, the
    stored cases of its own class each counted ``n / (n - 1)`` times for the ``n`` of that class.
    """
    result = np.zeros((level.shape[0], len(profiles.settings)))
    if level.shape[0] == 0:
        return result
    counted, low = counts(level, classes, skip)
    table = profiles.up_to(low + counted.shape[2] - 1)[:, low:]
    votes = _log_votes(counted, table)
    back = None
    if skip is not None:
        # The class of a case answered without itself has one stored case fewer than when
        # another case is answered. What its stored cases count for is scaled back to its full
        # number of cases: without that, a read that barely tells one stored case from another
        # ranks the cases by the class they lost a case in.
        of_class = np.bincount(classes, minlength=2).astype(np.float64)
        own = classes[skip]
        rows = np.arange(level.shape[0])
        back = np.ones((level.shape[0], 2))
        back[rows, own] = of_class[own] / np.maximum(of_class[own] - 1.0, 1.0)
        votes += np.log(back)[:, :, None]
    floor = EMPTY + np.log(counted.sum(axis=2) + 1.0)
    votes = np.where(np.isfinite(votes), votes, floor[:, :, None])
    # Rounded, so that two cases with the same levels get the same score in any batch.
    result[:, profiles.votes] = np.round(votes[:, 1, :] - votes[:, 0, :], DECIMALS)
    for j in profiles.neighbours:
        result[:, j] = _neighbour_scores(counted, int(profiles.settings[j].value), back)
    return result


def is_class_one(profile: str, score: Floats) -> npt.NDArray[np.int8]:
    """Return the class a score stands for."""
    answered: npt.NDArray[np.int8] = (score > (0.5 if profile == "knn" else 0.0)).astype(np.int8)
    return answered


def positions(rank: npt.NDArray[np.int32], steps: int) -> npt.NDArray[np.int32]:
    """Place the ranks of an ordered column of ``steps + 1`` ranks on the scale from 0 to ``TOP``.

    A rank is then written as its side of each of ``TOP`` boundaries, spread evenly between
    the ranks, and two ranks share the boundaries that are not between them: ``TOP`` minus the
    distance of their positions. A missing value, -1, stays -1.
    """
    if not 1 <= steps <= TOP:
        raise ValueError(f"an ordered column has from 2 to {TOP + 1} ranks, not {steps + 1}")
    placed: npt.NDArray[np.int32] = np.where(rank < 0, -1, TOP * rank // steps).astype(np.int32)
    return placed


@dataclass(frozen=True)
class Table:
    """How the rows of a table share cells, column by column.

    ``ordered[j]``: whether the codes of column ``j`` are positions on the scale from 0 to
    ``TOP``, and not categories. ``weights[j]``: how many times the column counts in the
    weighted family.
    """

    ordered: npt.NDArray[np.bool_]
    weights: npt.NDArray[np.int64]

    def __post_init__(self) -> None:
        if HEAVIEST * TOP * len(self.ordered) > _MASK:
            raise ValueError(f"{len(self.ordered)} columns are more than a count can hold")
        if len(self.weights) and not (
            int(self.weights.min()) >= 1 and int(self.weights.max()) <= HEAVIEST
        ):
            raise ValueError(f"the weight of a column is between 1 and {HEAVIEST}")

    def worth(self, j: int) -> npt.NDArray[np.int64]:
        """Return what two rows share in column ``j`` at each distance of their codes, packed.

        One integer holds the three counts: the cells shared in the family ``s``, in ``t`` and
        in ``tw``. A column of categories has one entry, for the same category. An ordered
        column has ``TOP + 2``: after the largest distance comes the entry of a missing value,
        which shares nothing.
        """
        distance = np.arange(TOP + 2) if self.ordered[j] else np.array([0])
        cells = np.where(distance <= TOP, TOP - distance, 0)
        same = (distance == 0).astype(np.int64)
        packed: npt.NDArray[np.int64] = (
            same + (cells << _BITS) + ((int(self.weights[j]) * cells) << (2 * _BITS))
        )
        return packed


FAMILIES = ("s", "t", "tw")


def table_levels(
    query: npt.NDArray[np.int32], memory: npt.NDArray[np.int32], table: Table
) -> dict[str, Levels]:
    """Return the level of every stored row for each row to answer, in three families of cells.

    ``query`` and ``memory`` hold one code a cell: for a column of categories, which category;
    for an ordered column, the position of ``positions``; -1 when the row has no known value
    there, and it then shares nothing in that column.

    ``s``: one cell a column, shared when two rows have the same code. ``t``: every column is
    worth ``TOP`` cells; two rows share them all in a column of categories when they have the
    same category, and in an ordered column they share ``TOP`` minus the distance of their
    positions. ``tw``: as ``t``, each column counted ``weights[j]`` times.

    Each family is the number of features two sets share, a feature counted as many times as
    its column weighs.
    """
    rows, n = query.shape[0], memory.shape[0]
    packed = np.zeros((rows, n), dtype=np.int64)
    distance = np.empty((rows, n), dtype=np.int64)
    shared = np.empty((rows, n), dtype=np.int64)
    same = np.empty((rows, n), dtype=np.bool_)
    for j in range(query.shape[1]):
        worth = table.worth(j)
        mine, theirs = query[:, j].astype(np.int64), memory[:, j].astype(np.int64)
        if table.ordered[j]:
            np.subtract(mine[:, None], theirs[None, :], out=distance)
            np.abs(distance, out=distance)
            distance[mine < 0, :] = TOP + 1  # the entry of a missing value
            distance[:, theirs < 0] = TOP + 1
            np.take(worth, distance, out=shared)
        else:
            # A missing value is given two codes, one on each side, so that it equals nothing.
            np.equal(np.where(mine < 0, -2, mine)[:, None], theirs[None, :], out=same)
            np.multiply(same, worth[0], out=shared)
        np.add(packed, shared, out=packed)
    return {
        "s": packed & _MASK,
        "t": (packed >> _BITS) & _MASK,
        "tw": packed >> (2 * _BITS),
    }


SET_FAMILIES = ("s", "sw")


def set_levels(
    query: sp.csr_array, memory: sp.csr_array, weights: npt.NDArray[np.int64]
) -> dict[str, Levels]:
    """Return the level of every stored case for each case to answer, for sets of features.

    ``s``: the number of features shared. ``sw``: each feature counted ``weights[f]`` times.
    """
    mine = sp.csr_array(query, dtype=np.int64)
    theirs = sp.csr_array(memory, dtype=np.int64).T.tocsr()
    weighted = sp.csr_array(mine.multiply(weights[None, :]))
    return {
        "s": np.asarray((mine @ theirs).toarray(), dtype=np.int64),
        "sw": np.asarray((weighted @ theirs).toarray(), dtype=np.int64),
    }


def kernel(level: Levels, profile: Floats, top: int) -> Floats:
    """Return ``phi`` of the levels, divided by ``phi(top)``.

    ``profile``: ``log phi`` at every level up to ``top``, the largest level a stored case has
    with itself, which no level exceeds. The division is by one number, so the sets of cells a
    profile adds up are counted as they are: a profile of order ``d`` is a sum of terms of at
    most ``d`` cells, whatever cells a case lacks.
    """
    if not np.isfinite(profile[top]):  # no stored case has a cell
        return np.zeros(level.shape)
    values: Floats = np.exp(profile[level] - profile[top])
    return values


def significant(values: Floats, bits: int = 40) -> Floats:
    """Round to ``bits`` binary digits, so that equal sums added in another order are equal."""
    mantissa, exponent = np.frexp(values)
    rounded: Floats = np.ldexp(np.round(np.ldexp(mantissa, bits)), exponent - bits)
    return rounded


def batches(rows: int, stored: int) -> list[slice]:
    """Cut the rows to answer into batches whose tables of levels hold about ``BLOCK`` elements."""
    size = max(1, BLOCK // max(stored, 1))
    return [slice(start, min(start + size, rows)) for start in range(0, rows, size)]
