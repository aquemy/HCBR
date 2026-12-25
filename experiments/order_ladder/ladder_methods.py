"""The arms of the order-ladder study: votes of stored cases, and the bars they are set against.

``table_arms`` answers the rows of a table and ``set_arms`` cases that are sets of features.
Both hand the arms of the stress benchmark to its own code, unchanged, and add the votes of
``ladder_kernel``: a family of cells crossed with a profile, named ``family_profile``.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import numpy.typing as npt
import pandas as pd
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

#: Stored cases of a vote: the first training cases, in the order given.
MEMORY = 10_000
#: Stored cases answered without themselves to choose a setting: the first of them.
SAMPLE = 2_000
#: Parts the training cases are cut into to find the merit of a column.
MERIT_FOLDS = 5
#: The solved strengths are fitted when there are at most this many training cases.
RIDGE_ROWS = 3_000
#: What the solved strengths choose their penalty among, from the strongest.
RIDGE_GRID = (10.0, 1.0, 0.1, 0.01, 0.001)
#: Settings the tuned boosted trees choose among; the first is the default.
CONFIGS = 10
#: Trees a setting of the tuned boosted trees may grow before it is stopped.
MOST_TREES = 1000
PATIENCE = 50
HELD_OUT = 0.2

#: The arms of the stress benchmark answered again here, by its own code.
TABLE_BARS = ("hcbr", "hcbr_cv", "nb", "lr", "lr_raw", "gbt")
SET_BARS = ("hcbr", "hcbr_0", "nb", "lr", "gbt")
NEW_BARS = ("gbt_tuned", "cat")
TABLE_VOTES = tuple(f"{family}_{profile}" for family in lk.FAMILIES for profile in lk.PROFILES)
SET_VOTES = tuple(f"{family}_{profile}" for family in lk.SET_FAMILIES for profile in lk.PROFILES)
#: The vote whose strengths are solved, and the name of the arm that solves them.
SOLVED = ("tw", "kvA")
RIDGE = "tw_kvA_ridge"
TABLE_ARMS = (*TABLE_BARS, *NEW_BARS, *TABLE_VOTES, RIDGE)
SET_ARMS = (*SET_BARS, *SET_VOTES)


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

    The column of the largest merit weighs ``HEAVIEST`` and one of merit 0 weighs 1: no column
    is left out, since one that says nothing alone may say something with another.
    """
    merit = merits(codes, labels)
    if merit.max(initial=0.0) <= 0.0:
        return np.ones(codes.shape[1], dtype=np.int64)
    weights: npt.NDArray[np.int64] = 1 + np.rint((lk.HEAVIEST - 1) * merit / merit.max()).astype(
        np.int64
    )
    return weights


LevelsOf = Callable[[slice], dict[str, lk.Levels]]


def _area(labels: Labels, score: lk.Floats) -> float:
    return float(roc_auc_score(labels, score)) if 0 < int(labels.sum()) < len(labels) else 0.5


def vote_arms(
    families: Sequence[str],
    classes: Labels,
    stored_levels: LevelsOf,
    answer_levels: LevelsOf,
    n_answers: int,
) -> tuple[dict[str, Answer], dict[str, lk.Setting]]:
    """Answer cases with every profile on every family of cells.

    ``classes``: the classes of the stored cases. ``stored_levels(rows)``: the levels of every
    stored case for the stored cases ``rows``, by family; ``answer_levels(rows)``: the same for
    the cases to answer. Each arm chooses its setting by the area under the curve of the first
    ``SAMPLE`` stored cases, each answered by the others; of several best, the first listed.
    Also returned: the setting each arm chose.
    """
    everything = lk.settings()
    profiles = lk.Profiles(everything)
    sample = min(SAMPLE, len(classes))
    held = {family: np.empty((sample, len(everything))) for family in families}
    for rows in lk.batches(sample, len(classes)):
        levels = stored_levels(rows)
        skip = np.arange(rows.start, rows.stop, dtype=np.int64)
        for family in families:
            held[family][rows] = lk.scores(levels[family], classes, profiles, skip)

    chosen: dict[str, list[lk.Setting]] = {}
    for family in families:
        areas = [_area(classes[:sample], held[family][:, j]) for j in range(len(everything))]
        chosen[family] = []
        for profile in lk.PROFILES:
            of_profile = [j for j, s in enumerate(everything) if s.profile == profile]
            chosen[family].append(everything[max(of_profile, key=lambda j: areas[j])])

    answering = {family: lk.Profiles(chosen[family]) for family in families}
    score = {family: np.empty((n_answers, len(lk.PROFILES))) for family in families}
    for rows in lk.batches(n_answers, len(classes)):
        levels = answer_levels(rows)
        for family in families:
            score[family][rows] = lk.scores(levels[family], classes, answering[family])

    answers = {}
    settings = {}
    for family in families:
        for j, setting in enumerate(chosen[family]):
            arm = f"{family}_{setting.profile}"
            scored = score[family][:, j]
            answers[arm] = Answer(lk.is_class_one(setting.profile, scored), scored, setting.choice)
            settings[arm] = setting
    return answers, settings


def _kernel(level: lk.Levels, own: lk.Levels, theirs: lk.Levels, profile: lk.Floats) -> lk.Floats:
    """Return ``phi`` of the levels, divided so that a case with itself gives 1.

    ``own`` and ``theirs``: the level of each case of the rows, and of the columns, with itself.
    """
    with np.errstate(invalid="ignore"):
        scaled = profile[level] - 0.5 * profile[own][:, None] - 0.5 * profile[theirs][None, :]
    kernel: lk.Floats = np.exp(np.where(np.isfinite(scaled), scaled, -np.inf))
    return kernel


def solved_strengths(
    classes: Labels,
    own: lk.Levels,
    stored_levels: LevelsOf,
    answer_own: lk.Levels,
    answer_levels: LevelsOf,
    family: str,
    setting: lk.Setting,
) -> Answer:
    """Answer cases with a strength per stored case, solved and not counted.

    The vote of ``setting`` gives each stored case the strength +1 or -1 of its class. Here the
    strengths are those of a ridge regression of the classes on the same kernel, with the
    penalty chosen by the area under the curve of the stored cases, each answered by the
    regression fitted without it, which has a closed form.
    """
    n = len(classes)
    top = int(max(own.max(initial=0), answer_own.max(initial=0)))
    profile = lk.log_profile(lk.ORDERS[setting.profile], setting.value, top)
    kernel = np.empty((n, n))
    for rows in lk.batches(n, n):
        kernel[rows] = _kernel(stored_levels(rows)[family], own[rows], own, profile)
    target = 2.0 * classes - 1.0
    values, vectors = np.linalg.eigh((kernel + kernel.T) / 2)
    values = np.maximum(values, 0.0)
    projected = vectors.T @ target

    def strengths(penalty: float) -> lk.Floats:
        solved: lk.Floats = vectors @ (projected / (values + penalty))
        return solved

    def without_itself(penalty: float) -> float:
        leverage = (vectors**2) @ (1.0 / (values + penalty))
        return _area(classes, target - strengths(penalty) / leverage)

    penalty = max(RIDGE_GRID, key=without_itself)
    strength = strengths(penalty)
    score = np.empty(len(answer_own))
    for rows in lk.batches(len(answer_own), n):
        score[rows] = (
            _kernel(answer_levels(rows)[family], answer_own[rows], own, profile) @ strength
        )
    return Answer((score > 0).astype(np.int8), score, f"{setting.choice},penalty={penalty}")


def table_votes(
    train: npt.NDArray[np.object_],
    labels: Labels,
    test: npt.NDArray[np.object_],
    with_solved: bool,
) -> dict[str, Answer]:
    """Answer the rows of a table with the votes, and with the solved strengths if asked.

    The cells are those of the encoder of the stress benchmark, learned on the training rows.
    An ordered column is placed on the scale of ``ladder_kernel.positions``. The weights of the
    columns come from the training rows, and the stored rows are the first ``MEMORY`` of them.
    """
    encoder = FeatureSetEncoder(n_bins=stress_methods.BINS).fit(train)
    codes = column_codes(encoder, encoder.transform(train))
    answer = column_codes(encoder, encoder.transform(test))
    weights = merit_weights(codes, labels)
    steps = column_steps(encoder)
    for j in np.flatnonzero(steps):
        codes[:, j] = lk.positions(codes[:, j], int(steps[j]))
        answer[:, j] = lk.positions(answer[:, j], int(steps[j]))
    table = lk.Table(steps > 0, weights)
    stored, classes = codes[:MEMORY], labels[:MEMORY]

    def stored_levels(rows: slice) -> dict[str, lk.Levels]:
        return lk.table_levels(stored[rows], stored, table)

    def answer_levels(rows: slice) -> dict[str, lk.Levels]:
        return lk.table_levels(answer[rows], stored, table)

    answers, settings = vote_arms(lk.FAMILIES, classes, stored_levels, answer_levels, len(answer))
    if with_solved:
        worth = lk.TOP * weights
        answers[RIDGE] = solved_strengths(
            classes,
            (stored >= 0) @ worth,
            stored_levels,
            (answer >= 0) @ worth,
            answer_levels,
            SOLVED[0],
            settings["_".join(SOLVED)],
        )
    return answers


def set_votes(train: sp.csr_array, labels: Labels, test: sp.csr_array) -> dict[str, Answer]:
    """Answer cases that are sets of features with the votes.

    A feature weighs by its merit as a column of two values, present and absent, and the stored
    cases are the first ``MEMORY`` training cases.
    """
    present = np.asarray(sp.csr_array(train, dtype=np.int32).toarray(), dtype=np.int32)
    weights = merit_weights(present, labels)
    stored, classes = sp.csr_array(train)[:MEMORY], labels[:MEMORY]
    answer = sp.csr_array(test)

    def stored_levels(rows: slice) -> dict[str, lk.Levels]:
        return lk.set_levels(stored[rows], stored, weights)

    def answer_levels(rows: slice) -> dict[str, lk.Levels]:
        return lk.set_levels(answer[rows], stored, weights)

    answers, _ = vote_arms(lk.SET_FAMILIES, classes, stored_levels, answer_levels, answer.shape[0])
    return answers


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


def tuned_boosting(train: pd.DataFrame, labels: Labels, test: pd.DataFrame, seed: int) -> Answer:
    """Answer with boosted trees whose setting and number of trees are chosen on held-out rows.

    A fifth of the training rows is held out. Each setting grows trees until the loss on the
    held-out rows has not improved for ``PATIENCE`` trees; the setting of the best area under
    the curve there, the first listed of several, is fitted again on all the training rows with
    the number of trees it stopped at.
    """
    cut = StratifiedShuffleSplit(n_splits=1, test_size=HELD_OUT, random_state=seed)
    kept, held = next(cut.split(np.zeros(len(labels)), labels))
    best: tuple[float, int, int] = (-1.0, 0, 1)
    settings = tuned_settings(seed)
    for at, setting in enumerate(settings):
        model = _boosted(seed, MOST_TREES, setting).fit(
            train.iloc[kept],
            labels[kept],
            eval_X=train.iloc[held],
            eval_y=labels[held],
            callbacks=[lightgbm.early_stopping(PATIENCE, verbose=False)],
        )
        area = _area(labels[held], np.asarray(model.predict_proba(train.iloc[held]))[:, 1])
        if area > best[0]:
            best = (area, at, max(int(model.best_iteration_ or MOST_TREES), 1))
    _, at, trees = best
    model = _boosted(seed, trees, settings[at]).fit(train, labels)
    score = np.asarray(model.predict(test, raw_score=True), dtype=np.float64)
    return Answer(np.asarray(model.predict(test)), score, f"setting={at},trees={trees}")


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


def table_arms(
    train: pd.DataFrame,
    labels: Labels,
    test: pd.DataFrame,
    seed: int,
    arms: Sequence[str] = TABLE_ARMS,
) -> dict[str, Answer]:
    """Answer the rows of a table with each of ``arms``; the training rows in the order given.

    The solved strengths are answered only when there are at most ``RIDGE_ROWS`` training rows.
    The votes are timed together: each of their answers carries the seconds of them all.
    """
    unknown = sorted(set(arms) - set(TABLE_ARMS))
    if unknown:
        raise ValueError(f"unknown arms {unknown}")
    answers: dict[str, Answer] = {}
    bars = [arm for arm in arms if arm in TABLE_BARS]
    if bars:
        answers.update(stress_methods.table_arms(train, labels, test, seed, bars))

    if set(arms) & set(NEW_BARS):
        plain_train, plain_test = stress_methods._plain(train), stress_methods._plain(test)
        _, categories = stress_methods.split_columns(plain_train)
        if "gbt_tuned" in arms:
            a, b = stress_methods._for_boosting(plain_train, plain_test, categories)
            answers["gbt_tuned"] = stress_methods._timed(lambda: tuned_boosting(a, labels, b, seed))
        if "cat" in arms:
            answers["cat"] = stress_methods._timed(
                lambda: catboost_default(plain_train, labels, plain_test, categories, seed)
            )

    votes = [arm for arm in arms if arm in TABLE_VOTES or arm == RIDGE]
    if votes:
        with_solved = RIDGE in arms and len(labels) <= RIDGE_ROWS
        held: dict[str, Answer] = {}

        def all_votes() -> Answer:
            held.update(
                table_votes(
                    stress_methods.cells(train), labels, stress_methods.cells(test), with_solved
                )
            )
            return next(iter(held.values()))

        seconds = stress_methods._timed(all_votes).seconds
        for arm in votes:
            if arm in held:
                found = held[arm]
                answers[arm] = Answer(found.predicted, found.score, found.choice, 0, seconds)
    return {arm: answers[arm] for arm in arms if arm in answers}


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
    votes = [arm for arm in arms if arm in SET_VOTES]
    if votes:
        held: dict[str, Answer] = {}

        def all_votes() -> Answer:
            held.update(set_votes(sp.csr_array(train), labels, sp.csr_array(test)))
            return next(iter(held.values()))

        seconds = stress_methods._timed(all_votes).seconds
        for arm in votes:
            found = held[arm]
            answers[arm] = Answer(found.predicted, found.score, found.choice, 0, seconds)
    return {arm: answers[arm] for arm in arms}
