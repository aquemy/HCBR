"""The arms of the order-ladder study: two reads of stored cases, and the bars they are set against.

``table_arms`` answers the rows of a table and ``set_arms`` cases that are sets of features.
Both hand the arms of the stress benchmark to its own code, unchanged, and add the reads of
``ladder_kernel``, each a family of cells crossed with a profile:

    family_profile          counted: a stored case votes for its class, weighted by the profile
    family_profile_ridge    solved: a stored case has a strength, solved by a ridge regression
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.linalg
import scipy.sparse as sp
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

import ladder_kernel as lk
from hcbr import FeatureSetEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stress"))

import stress_methods
from stress_methods import Answer, Labels

#: Stored cases of a counted read: the first training cases, in the order given.
MEMORY = 10_000
#: Stored cases of a solved read, and of the counted reads set against it: the first of those.
SMALL = 3_000
#: Stored cases answered without themselves to choose a setting of a counted read: the first.
SAMPLE = 2_000
#: Parts the training cases are cut into to find the merit of a column.
MERIT_FOLDS = 5
#: The merit at which a column gets the largest weight even if no column has more.
FULL_MERIT = 0.1
#: What a solved read chooses its ``rho`` among, and its penalty, from the strongest. Under
#: the strongest penalty every strength is close to the class of its case, as in a counted read.
RIDGE_RHOS = lk.RHOS[1::2]
PENALTIES = (1000.0, 100.0, 10.0, 1.0, 0.1, 0.01, 0.001, 0.0001)
#: Parts the stored cases are cut into to choose them, each held out in turn.
CHOICE_FOLDS = 3
#: Settings the tuned boosted trees choose among; the first is the default.
CONFIGS = 10
#: Trees a setting of the boosted trees may grow before it is stopped.
MOST_TREES = 1000
MOST_STUMPS = 4000
PATIENCE = 50
HELD_OUT = 0.2

#: The arms of the stress benchmark answered again here, by its own code.
TABLE_BARS = ("hcbr", "hcbr_cv", "nb", "lr", "lr_raw", "gbt")
SET_BARS = ("hcbr", "hcbr_0", "nb", "lr", "gbt")
#: Two of them fitted on the stored cases only: the first ``SMALL`` and ``MEMORY`` training rows.
ROW_BARS = {
    "lr_3k": ("lr", SMALL),
    "gbt_3k": ("gbt", SMALL),
    "lr_10k": ("lr", MEMORY),
    "gbt_10k": ("gbt", MEMORY),
}
#: The ``_3k`` are ``gbt_add`` and ``gbt_tuned`` fitted on the first ``SMALL`` training rows.
NEW_BARS = ("gbt_add_3k", "gbt_tuned_3k", "gbt_add", "gbt_tuned", "cat")
TABLE_VOTES = tuple(f"{family}_{profile}" for family in lk.FAMILIES for profile in lk.PROFILES)
SET_VOTES = tuple(f"{family}_{profile}" for family in lk.SET_FAMILIES for profile in lk.PROFILES)
#: The counted reads also answered from the ``SMALL`` stored cases of the solved reads.
SMALL_VOTES = (("s", "kvA"), ("t", "kvA"), ("tw", "kvA"))
#: The solved reads: (family, profile). The ladder of orders is that of ``t``.
LADDER = ("kv1", "kv2", "kv3", "kvA")
TABLE_RIDGES = (
    *(("s", profile) for profile in ("kv1", "kv2", "kvA")),
    *(("t", profile) for profile in LADDER),
    ("tw", "kv1"),
    ("tw", "kvA"),
)
SET_RIDGES = (*(("s", profile) for profile in LADDER), ("sw", "kv1"), ("sw", "kvA"))


def small_vote(family: str, profile: str) -> str:
    """Name the counted read answered from the ``SMALL`` stored cases."""
    return f"{family}_{profile}_3k"


def ridge(family: str, profile: str) -> str:
    """Name a solved read."""
    return f"{family}_{profile}_ridge"


TABLE_READS = (
    *TABLE_VOTES,
    *(small_vote(*which) for which in SMALL_VOTES),
    *(ridge(*which) for which in TABLE_RIDGES),
)
SET_READS = (*SET_VOTES, *(ridge(*which) for which in SET_RIDGES))
TABLE_ARMS = (*TABLE_BARS, *ROW_BARS, *NEW_BARS, *TABLE_READS)
SET_ARMS = (*SET_BARS, *SET_READS)


def column_codes(encoder: FeatureSetEncoder, cases: sp.csr_array) -> npt.NDArray[np.int32]:
    """Return the sets of the encoder as one code a cell of the table.

    The code of a cell is the rank of its feature among the features of its column: of the
    interval for a column cut into intervals, of the value otherwise. -1 where the row has no
    feature in the column, or one that the training rows did not have.
    """
    column_of = np.asarray(encoder.feature_columns_, dtype=np.int64)
    n_columns = int(encoder.n_features_in_)
    known = int(encoder.n_features_out_) - n_columns
    first = np.searchsorted(column_of[:known], np.arange(n_columns))
    indices = np.asarray(cases.indices, dtype=np.int64)
    row_of = np.repeat(np.arange(cases.shape[0]), np.diff(cases.indptr))
    seen = indices < known
    codes = np.full((cases.shape[0], n_columns), -1, dtype=np.int32)
    columns = column_of[indices[seen]]
    codes[row_of[seen], columns] = indices[seen] - first[columns]
    return codes


def column_steps(encoder: FeatureSetEncoder) -> npt.NDArray[np.int64]:
    """Return, for each column, its number of ranks minus one if it is ordered, and 0 if not.

    A column is ordered when it was cut into intervals, or when its values are numbers: the
    encoder lists those in increasing order.
    """
    steps = np.zeros(int(encoder.n_features_in_), dtype=np.int64)
    for j, (values, cuts) in enumerate(zip(encoder.categories_, encoder.bin_edges_, strict=True)):
        if cuts is not None:
            steps[j] = len(cuts)
        elif values is not None and all(
            isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
            for v in values
        ):
            steps[j] = max(len(values) - 1, 0)
    return steps


def place(
    train: npt.NDArray[np.int32], other: npt.NDArray[np.int32], steps: npt.NDArray[np.int64]
) -> npt.NDArray[np.bool_]:
    """Put the ordered columns on the scale of ``ladder_kernel.positions``, in place.

    The ranks counted are those a training row has: an interval no training row falls in takes
    no room on the scale, and a row to answer that falls in one is placed with the next rank
    above that a training row has, or the last. Returns which columns are ordered: those of
    ``steps`` in which the training rows have at least two ranks.
    """
    ordered = np.zeros(len(steps), dtype=np.bool_)
    for j in np.flatnonzero(steps):
        held = np.unique(train[:, j][train[:, j] >= 0])
        if len(held) < 2:
            continue
        ordered[j] = True
        for codes in (train, other):
            rank = np.minimum(np.searchsorted(held, codes[:, j]), len(held) - 1)
            rank = np.where(codes[:, j] < 0, -1, rank).astype(np.int32)
            codes[:, j] = lk.positions(rank, len(held) - 1)
    return ordered


def merits(codes: npt.NDArray[np.int32], labels: Labels) -> lk.Floats:
    """Return how well each column alone orders the cases, above chance.

    The cases are cut into ``MERIT_FOLDS`` parts by their position. A case is scored by the
    share of class 1 among the cases of the other parts with the same code in the column, one
    case of the share of the classes there added; the merit of the column is the area under
    the curve of that score, minus one half, or 0 when that is negative. A column that says
    nothing alone has merit 0, and so does one whose codes are all different.
    """
    n, ones = len(labels), int(labels.sum())
    result = np.zeros(codes.shape[1])
    if n < MERIT_FOLDS or ones in (0, n):
        return result
    truth = labels.astype(np.float64)
    part = np.arange(n) % MERIT_FOLDS
    in_part = np.bincount(part, minlength=MERIT_FOLDS)
    ones_in_part = np.bincount(part, weights=truth, minlength=MERIT_FOLDS)
    prior = ((ones - ones_in_part) / (n - in_part))[part]
    for j in range(codes.shape[1]):
        code = codes[:, j]
        has = code >= 0
        at = code[has].astype(np.int64) * MERIT_FOLDS + part[has]
        size = MERIT_FOLDS * (int(code.max(initial=-1)) + 1)
        cases = np.bincount(at, minlength=size).reshape(-1, MERIT_FOLDS)
        of_class_one = np.bincount(at, weights=truth[has], minlength=size).reshape(-1, MERIT_FOLDS)
        elsewhere = (cases.sum(axis=1, keepdims=True) - cases).ravel()[at]
        ones_elsewhere = (of_class_one.sum(axis=1, keepdims=True) - of_class_one).ravel()[at]
        share = prior.copy()
        share[has] = (ones_elsewhere + prior[has]) / (elsewhere + 1.0)
        result[j] = max(float(roc_auc_score(labels, share)) - 0.5, 0.0)
    return result


def merit_weights(codes: npt.NDArray[np.int32], labels: Labels) -> npt.NDArray[np.int64]:
    """Return a weight from 1 to ``HEAVIEST`` for each column, by its merit.

    The column of the largest merit weighs ``HEAVIEST`` when that merit is at least
    ``FULL_MERIT``, and less in proportion when it is not: merits that are all small are noise
    and leave every weight at 1. A column of merit 0 weighs 1: no column is left out, since
    one that says nothing alone may say something with another.
    """
    merit = merits(codes, labels)
    scale = max(float(merit.max(initial=0.0)), FULL_MERIT)
    weights: npt.NDArray[np.int64] = 1 + np.rint((lk.HEAVIEST - 1) * merit / scale).astype(np.int64)
    return weights


LevelsOf = Callable[[slice], dict[str, lk.Levels]]


def _area(labels: Labels, score: lk.Floats) -> float:
    return float(roc_auc_score(labels, score)) if 0 < int(labels.sum()) < len(labels) else 0.5


@dataclass(frozen=True)
class Cases:
    """Stored cases and cases to answer, by the levels they have for the stored cases.

    ``classes``: the classes of the stored cases. ``stored_levels(rows)``: the levels of every
    stored case for the stored cases ``rows``, by family; ``answer_levels(rows)``: the same for
    the cases to answer, of which there are ``n_answers``.
    """

    classes: Labels
    stored_levels: LevelsOf
    answer_levels: LevelsOf
    n_answers: int


def _best(areas: Sequence[float], everything: list[lk.Setting], profile: str) -> lk.Setting:
    of_profile = [j for j, s in enumerate(everything) if s.profile == profile]
    return everything[max(of_profile, key=lambda j: areas[j])]


@dataclass(frozen=True)
class Solved:
    """A solved read: its setting, its penalty, and the strength of each stored case.

    ``profile``: ``log phi`` up to ``top``, the largest level a stored case has with itself.
    ``offset``: the mean of the classes, written +1 and -1, which the strengths are solved
    around.
    """

    setting: lk.Setting
    penalty: float
    profile: lk.Floats
    top: int
    offset: float
    strength: lk.Floats

    @property
    def choice(self) -> str:
        """Return the setting and the penalty as they are recorded."""
        return ",".join(part for part in (self.setting.choice, f"penalty={self.penalty!r}") if part)

    def scores(self, level: lk.Levels) -> lk.Floats:
        """Score cases by their levels for the stored cases: the strengths they add up.

        The mean of the classes is not in the score: next to it, the sums of a steep profile
        on a wide table would be lost in the last digits, and with them the ranking the setting
        was chosen on. ``answers`` adds it.
        """
        return lk.significant(lk.kernel(level, self.profile, self.top) @ self.strength)

    def answers(self, score: lk.Floats) -> npt.NDArray[np.int8]:
        """Return the class each score stands for: class 1 where the regression is above 0."""
        answered: npt.NDArray[np.int8] = (self.offset + score > 0).astype(np.int8)
        return answered


def _strengths(gram: lk.Floats, classes: Labels, penalty: float) -> tuple[float, lk.Floats]:
    """Solve a ridge regression of the classes around their mean: the mean, and the strengths."""
    target = 2.0 * classes.astype(np.float64) - 1.0
    offset = float(target.mean())
    factor = scipy.linalg.cho_factor(
        gram + penalty * np.eye(len(target)), lower=True, check_finite=False
    )
    solved: lk.Floats = scipy.linalg.cho_solve(factor, target - offset, check_finite=False)
    return offset, solved


def choice_folds(classes: Labels) -> npt.NDArray[np.int64]:
    """Cut the stored cases into ``CHOICE_FOLDS`` parts: the cases of a class dealt in turn."""
    part = np.empty(len(classes), dtype=np.int64)
    for of_class in (0, 1):
        cases = np.flatnonzero(classes == of_class)
        part[cases] = np.arange(len(cases)) % CHOICE_FOLDS
    return part


def solve(level: lk.Levels, classes: Labels, profile: str) -> Solved:
    """Solve the strengths of stored cases for one profile, with ``rho`` and a penalty chosen.

    ``level``: the levels of the stored cases for one another. The strengths are those of a
    ridge regression of the classes, written +1 and -1, around their mean, on the kernel of the
    profile. Each ``rho`` and penalty is judged by the area under the curve of each part of
    ``choice_folds``, answered by a fit on the other parts; the first listed of the best mean
    is then fitted on all the stored cases.
    """
    top = int(level.diagonal().max(initial=0))
    part = choice_folds(classes)
    if profile == "kv1":
        candidates = [lk.Setting("kv1", "", 0.0)]
    else:
        candidates = [lk.Setting(profile, f"rho={rho!r}", rho) for rho in RIDGE_RHOS]
    best: tuple[float, lk.Setting, float] = (-1.0, candidates[0], PENALTIES[0])
    for setting in candidates:
        gram = lk.kernel(level, lk.log_profile(lk.ORDERS[profile], setting.value, top), top)
        areas = np.zeros(len(PENALTIES))
        for fold in range(CHOICE_FOLDS):
            fit, held = np.flatnonzero(part != fold), np.flatnonzero(part == fold)
            among, across = gram[np.ix_(fit, fit)], gram[np.ix_(held, fit)]
            for at, penalty in enumerate(PENALTIES):
                _, strength = _strengths(among, classes[fit], penalty)
                areas[at] += _area(classes[held], across @ strength) / CHOICE_FOLDS
        at = int(np.argmax(areas))
        if areas[at] > best[0]:
            best = (float(areas[at]), setting, PENALTIES[at])
    _, setting, penalty = best
    log_phi = lk.log_profile(lk.ORDERS[profile], setting.value, top)
    offset, strength = _strengths(lk.kernel(level, log_phi, top), classes, penalty)
    return Solved(setting, penalty, log_phi, top, offset, strength)


def read_arms(
    cases: Cases,
    families: Sequence[str],
    small_votes: Sequence[tuple[str, str]],
    ridges: Sequence[tuple[str, str]],
) -> dict[str, Answer]:
    """Answer cases with the counted reads of every family, and the solved reads asked for.

    A counted read chooses its setting on the first ``SAMPLE`` stored cases, each answered by
    the stored cases of the other parts of ``choice_folds``: the best mean over the parts of the
    area under the curve, and of several best the first listed. ``small_votes`` are answered
    again from the first ``SMALL`` stored cases only, with a setting chosen among those.
    ``ridges`` are solved on the same ``SMALL`` cases.
    """
    classes = cases.classes
    n = len(classes)
    small, sample = min(SMALL, n), min(SAMPLE, n)
    everything = lk.settings()
    profiles = lk.Profiles(everything)
    small_families = sorted({family for family, _ in small_votes})
    ridge_families = sorted({family for family, _ in ridges})

    # A stored case of the sample is answered by the stored cases of the other parts.
    part, part_small = choice_folds(classes), choice_folds(classes[:small])
    held = {family: np.empty((sample, len(everything))) for family in families}
    held_small = {family: np.empty((sample, len(everything))) for family in small_families}
    for rows in lk.batches(sample, n):
        levels = cases.stored_levels(rows)
        at = np.arange(rows.start, rows.stop)
        for fold in range(CHOICE_FOLDS):
            mine, others = np.flatnonzero(part[at] == fold), np.flatnonzero(part != fold)
            for family in families:
                held[family][at[mine]] = lk.scores(
                    levels[family][np.ix_(mine, others)], classes[others], profiles
                )
            mine = np.flatnonzero(part_small[at] == fold)
            others = np.flatnonzero(part_small != fold)
            for family in small_families:
                held_small[family][at[mine]] = lk.scores(
                    levels[family][np.ix_(mine, others)], classes[others], profiles
                )

    def chosen(scored: lk.Floats, parts: npt.NDArray[np.int64], profile: str) -> lk.Setting:
        areas = [
            float(
                np.mean(
                    [
                        _area(classes[:sample][parts == fold], scored[parts == fold, j])
                        for fold in range(CHOICE_FOLDS)
                    ]
                )
            )
            for j in range(len(everything))
        ]
        return _best(areas, everything, profile)

    counted = {
        family: [chosen(held[family], part[:sample], p) for p in lk.PROFILES] for family in families
    }
    counted_small = {
        (family, profile): chosen(held_small[family], part_small[:sample], profile)
        for family, profile in small_votes
    }

    solved: dict[tuple[str, str], Solved] = {}
    if ridges:
        between = {family: np.empty((small, small), dtype=np.int64) for family in ridge_families}
        for rows in lk.batches(small, n):
            levels = cases.stored_levels(rows)
            for family in ridge_families:
                between[family][rows] = levels[family][:, :small]
        for family, profile in ridges:
            solved[family, profile] = solve(between[family], classes[:small], profile)

    answering = {family: lk.Profiles(counted[family]) for family in families}
    answering_small = {which: lk.Profiles([setting]) for which, setting in counted_small.items()}
    score = {family: np.empty((cases.n_answers, len(lk.PROFILES))) for family in families}
    score_small = {which: np.empty(cases.n_answers) for which in small_votes}
    score_solved = {which: np.empty(cases.n_answers) for which in ridges}
    for rows in lk.batches(cases.n_answers, n):
        levels = cases.answer_levels(rows)
        for family in families:
            score[family][rows] = lk.scores(levels[family], classes, answering[family])
        for which in small_votes:
            score_small[which][rows] = lk.scores(
                levels[which[0]][:, :small], classes[:small], answering_small[which]
            )[:, 0]
        for which, read in solved.items():
            score_solved[which][rows] = read.scores(levels[which[0]][:, :small])

    answers = {}
    for family in families:
        for j, setting in enumerate(counted[family]):
            scored = score[family][:, j]
            answers[f"{family}_{setting.profile}"] = Answer(
                lk.is_class_one(setting.profile, scored), scored, setting.choice
            )
    for which, setting in counted_small.items():
        scored = score_small[which]
        answers[small_vote(*which)] = Answer(
            lk.is_class_one(setting.profile, scored), scored, setting.choice
        )
    for which, read in solved.items():
        scored = score_solved[which]
        answers[ridge(*which)] = Answer(read.answers(scored), scored, read.choice)
    return answers


def table_reads(
    train: npt.NDArray[np.object_], labels: Labels, test: npt.NDArray[np.object_]
) -> dict[str, Answer]:
    """Answer the rows of a table with the counted and the solved reads.

    The cells are those of the encoder of the stress benchmark, learned on the training rows.
    The weights of the columns come from the training rows too, and the stored rows are the
    first ``MEMORY`` of them.
    """
    encoder = FeatureSetEncoder(n_bins=stress_methods.BINS).fit(train)
    codes = column_codes(encoder, encoder.transform(train))
    answer = column_codes(encoder, encoder.transform(test))
    weights = merit_weights(codes, labels)
    table = lk.Table(place(codes, answer, column_steps(encoder)), weights)
    stored = codes[:MEMORY]
    cases = Cases(
        labels[:MEMORY],
        lambda rows: lk.table_levels(stored[rows], stored, table),
        lambda rows: lk.table_levels(answer[rows], stored, table),
        len(answer),
    )
    return read_arms(cases, lk.FAMILIES, SMALL_VOTES, TABLE_RIDGES)


def set_reads(train: sp.csr_array, labels: Labels, test: sp.csr_array) -> dict[str, Answer]:
    """Answer cases that are sets of features with the counted and the solved reads.

    A feature weighs by its merit as a column of two values, present and absent, and the stored
    cases are the first ``MEMORY`` training cases.
    """
    present = np.asarray(sp.csr_array(train, dtype=np.int32).toarray(), dtype=np.int32)
    weights = merit_weights(present, labels)
    stored = sp.csr_array(train, dtype=np.int64)[:MEMORY]
    answer = sp.csr_array(test, dtype=np.int64)
    cases = Cases(
        labels[:MEMORY],
        lambda rows: lk.set_levels(stored[rows], stored, weights),
        lambda rows: lk.set_levels(answer[rows], stored, weights),
        answer.shape[0],
    )
    return read_arms(cases, lk.SET_FAMILIES, (), SET_RIDGES)


def _drawn(rng: np.random.Generator) -> dict[str, Any]:
    def log_uniform(low: float, high: float) -> float:
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))

    return {
        "learning_rate": log_uniform(0.02, 0.2),
        "num_leaves": round(log_uniform(4, 128)),
        "min_child_samples": round(log_uniform(2, 64)),
        "colsample_bytree": float(rng.uniform(0.4, 1.0)),
        "subsample": float(rng.uniform(0.6, 1.0)),
        "subsample_freq": 1,
        "reg_lambda": log_uniform(1e-3, 10.0),
    }


def tuned_settings(seed: int) -> list[dict[str, Any]]:
    """Return the settings the tuned boosted trees choose among; the first is the default."""
    rng = np.random.default_rng([seed, 20261225])
    return [{}, *(_drawn(rng) for _ in range(CONFIGS - 1))]


def _boosted(seed: int, trees: int, setting: dict[str, Any]) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=trees,
        random_state=seed,
        n_jobs=1,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
        **setting,
    )


def _stopped(
    train: pd.DataFrame, labels: Labels, seed: int, most: int, setting: dict[str, Any]
) -> tuple[float, int]:
    """Grow a setting until the held-out fifth stops improving: its area there, and its trees."""
    cut = StratifiedShuffleSplit(n_splits=1, test_size=HELD_OUT, random_state=seed)
    kept, held = next(cut.split(np.zeros(len(labels)), labels))
    model = _boosted(seed, most, setting).fit(
        train.iloc[kept],
        labels[kept],
        eval_X=train.iloc[held],
        eval_y=labels[held],
        callbacks=[lightgbm.early_stopping(PATIENCE, verbose=False)],
    )
    area = _area(labels[held], np.asarray(model.predict_proba(train.iloc[held]))[:, 1])
    return area, max(int(model.best_iteration_ or most), 1)


def _refitted(
    train: pd.DataFrame,
    labels: Labels,
    test: pd.DataFrame,
    seed: int,
    trees: int,
    setting: dict[str, Any],
    choice: str,
) -> Answer:
    model = _boosted(seed, trees, setting).fit(train, labels)
    score = np.asarray(model.predict(test, raw_score=True), dtype=np.float64)
    return Answer(np.asarray(model.predict(test)), score, choice)


def tuned_boosting(train: pd.DataFrame, labels: Labels, test: pd.DataFrame, seed: int) -> Answer:
    """Answer with boosted trees whose setting and number of trees are chosen on held-out rows.

    A fifth of the training rows is held out. Each setting grows trees until the loss on the
    held-out rows has not improved for ``PATIENCE`` trees; the setting of the best area under
    the curve there, the first listed of several, is fitted again on all the training rows with
    the number of trees it stopped at.
    """
    settings = tuned_settings(seed)
    best: tuple[float, int, int] = (-1.0, 0, 1)
    for at, setting in enumerate(settings):
        area, trees = _stopped(train, labels, seed, MOST_TREES, setting)
        if area > best[0]:
            best = (area, at, trees)
    _, at, trees = best
    return _refitted(train, labels, test, seed, trees, settings[at], f"setting={at},trees={trees}")


def additive_boosting(train: pd.DataFrame, labels: Labels, test: pd.DataFrame, seed: int) -> Answer:
    """Answer with boosted trees of one split each, which add up one function per column.

    The number of trees is chosen as for the tuned trees, on the same held-out rows.
    """
    setting = {"num_leaves": 2}
    _, trees = _stopped(train, labels, seed, MOST_STUMPS, setting)
    return _refitted(train, labels, test, seed, trees, setting, f"trees={trees}")


def catboost_default(
    train: pd.DataFrame, labels: Labels, test: pd.DataFrame, categories: list[str], seed: int
) -> Answer:
    """Answer with CatBoost as it comes, on one thread."""
    model = CatBoostClassifier(
        random_seed=seed,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
        cat_features=categories,
    )
    model.fit(train, labels)
    score = np.asarray(model.predict(test, prediction_type="RawFormulaVal"), dtype=np.float64)
    return Answer((score > 0).astype(np.int8), score)


def _for_trees(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Return a table as LightGBM takes it, as CatBoost takes it, and its columns of categories."""
    plain_train, plain_test = stress_methods._plain(train), stress_methods._plain(test)
    _, categories = stress_methods.split_columns(plain_train)
    a, b = stress_methods._for_boosting(plain_train, plain_test, categories)
    return a, b, plain_train, plain_test, categories


def _all_at_once(reads: Callable[[], dict[str, Answer]]) -> dict[str, Answer]:
    """Run reads that are computed together; each answer carries the seconds of them all."""
    held: dict[str, Answer] = {}

    def run() -> Answer:
        held.update(reads())
        return next(iter(held.values()))

    seconds = stress_methods._timed(run).seconds
    return {arm: Answer(a.predicted, a.score, a.choice, 0, seconds) for arm, a in held.items()}


def table_arms(
    train: pd.DataFrame,
    labels: Labels,
    test: pd.DataFrame,
    seed: int,
    arms: Sequence[str] = TABLE_ARMS,
) -> dict[str, Answer]:
    """Answer the rows of a table with each of ``arms``; the training rows in the order given."""
    unknown = sorted(set(arms) - set(TABLE_ARMS))
    if unknown:
        raise ValueError(f"unknown arms {unknown}")
    answers: dict[str, Answer] = {}
    bars = [arm for arm in arms if arm in TABLE_BARS]
    if bars:
        answers.update(stress_methods.table_arms(train, labels, test, seed, bars))
    for rows in sorted({ROW_BARS[arm][1] for arm in arms if arm in ROW_BARS}):
        named = {arm: of for arm, (of, kept) in ROW_BARS.items() if kept == rows and arm in arms}
        fitted = stress_methods.table_arms(
            train.iloc[:rows], labels[:rows], test, seed, list(named.values())
        )
        answers.update({arm: fitted[of] for arm, of in named.items()})

    if set(arms) & {"gbt_add_3k", "gbt_tuned_3k"}:
        few_train, few_test, *_ = _for_trees(train.iloc[:SMALL], test)
        few = labels[:SMALL]
        if "gbt_add_3k" in arms:
            answers["gbt_add_3k"] = stress_methods._timed(
                lambda: additive_boosting(few_train, few, few_test, seed)
            )
        if "gbt_tuned_3k" in arms:
            answers["gbt_tuned_3k"] = stress_methods._timed(
                lambda: tuned_boosting(few_train, few, few_test, seed)
            )
    if set(arms) & {"gbt_add", "gbt_tuned", "cat"}:
        a, b, plain_train, plain_test, categories = _for_trees(train, test)
        if "gbt_add" in arms:
            answers["gbt_add"] = stress_methods._timed(
                lambda: additive_boosting(a, labels, b, seed)
            )
        if "gbt_tuned" in arms:
            answers["gbt_tuned"] = stress_methods._timed(lambda: tuned_boosting(a, labels, b, seed))
        if "cat" in arms:
            answers["cat"] = stress_methods._timed(
                lambda: catboost_default(plain_train, labels, plain_test, categories, seed)
            )

    if set(arms) & set(TABLE_READS):
        answers.update(
            _all_at_once(
                lambda: table_reads(stress_methods.cells(train), labels, stress_methods.cells(test))
            )
        )
    return {arm: answers[arm] for arm in arms}


def set_arms(
    train: Any, labels: Labels, test: Any, seed: int, arms: Sequence[str] = SET_ARMS
) -> dict[str, Answer]:
    """Answer cases that are sets of features with each of ``arms``."""
    unknown = sorted(set(arms) - set(SET_ARMS))
    if unknown:
        raise ValueError(f"unknown arms {unknown}")
    answers: dict[str, Answer] = {}
    bars = [arm for arm in arms if arm in SET_BARS]
    if bars:
        answers.update(stress_methods.set_arms(train, labels, test, seed, bars))
    if set(arms) & set(SET_READS):
        answers.update(
            _all_at_once(lambda: set_reads(sp.csr_array(train), labels, sp.csr_array(test)))
        )
    return {arm: answers[arm] for arm in arms}
