"""The methods of the stress benchmark, called arms: HCBR in several settings and its baselines.

``set_arms`` answers a problem whose cases are sets of features. ``table_arms`` answers one given
as a table: it turns the table into sets for HCBR and for the baselines that are given the same
information, and hands the columns themselves to the others.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.sparse as sp
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from hcbr import FeatureSetEncoder, HCBRClassifier

Labels = npt.NDArray[np.int8]

#: Intervals a column of numbers is cut into, for HCBR and the baselines given the same sets.
BINS = 16
OTHER_BINS = (4, 64)
#: What ``hcbr_cv`` chooses among, from the simplest: (intervals, epochs).
HCBR_GRID = tuple((bins, epochs) for bins in (4, 16, 64) for epochs in (0, 1, 5))
#: What the logistic regressions choose their penalty among, from the strongest.
LR_GRID = (10000.0, 1000.0, 100.0, 10.0, 1.0, 0.1, 0.01)
#: Folds a method cuts its training cases into to choose a setting.
INNER_FOLDS = 3
#: Folds a method cuts its training cases into to choose a cut. More than for a setting: the
#: cut is applied to the scores of a fit on all the training cases, and the scores of a fit on
#: fewer cases are on another scale, the more so the fewer.
CUT_FOLDS = 10
TREES = 100
FOREST_TREES = 300
RARE_CATEGORY = 10

SET_ARMS = (
    "hcbr",
    "hcbr_0",
    "hcbr_5",
    "hcbr_same",
    "hcbr_cut",
    "nb",
    "nb_cut",
    "lr",
    "lr_cut",
    "gbt",
    "gbt_cut",
)
#: The arms that answer class 1 above a cut chosen on the training cases, and the arm whose
#: scores each of them cuts.
CUT_ARMS = {"hcbr_cut": "hcbr", "nb_cut": "nb", "lr_cut": "lr", "gbt_cut": "gbt"}
#: The arms a table is answered with, in the order of the report.
TABLE_ARMS = (
    "hcbr",
    "hcbr_0",
    "hcbr_5",
    "hcbr_same",
    "hcbr_cut",
    "hcbr_raw",
    "hcbr_b4",
    "hcbr_b64",
    "hcbr_cv",
    "nb",
    "nb_cut",
    "lr",
    "lr_cut",
    "lr_raw",
    "rf",
    "gbt",
    "gbt_cut",
)
HCBR_SETTINGS: dict[str, tuple[str, int]] = {
    "hcbr": ("all_cases", 1),
    "hcbr_0": ("all_cases", 0),
    "hcbr_5": ("all_cases", 5),
    "hcbr_20": ("all_cases", 20),
    "hcbr_same": ("same_class", 1),
}


@dataclass(frozen=True)
class Answer:
    """What an arm says of the cases to answer.

    ``predicted``: its classes. ``score``: larger for a case it leans to class 1 on. ``choice``:
    the setting it chose on its training cases, if it chooses one. ``unconverged``: fits that
    stopped at their iteration limit. ``seconds``: fitting and answering, choices included.
    """

    predicted: Labels
    score: npt.NDArray[np.float64]
    choice: str = ""
    unconverged: int = 0
    seconds: float = 0.0


def as_matrix(cases: Any) -> sp.csr_matrix:
    """Return sets of features as the sparse matrix every library here accepts."""
    matrix = sp.csr_matrix(cases, dtype=np.float64)
    matrix.indices = matrix.indices.astype(np.int32)
    matrix.indptr = matrix.indptr.astype(np.int32)
    matrix.sort_indices()
    return matrix


def inner_folds(
    labels: Labels, seed: int
) -> list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
    """Cut training cases into the folds a method chooses a setting on."""
    folds = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
    return list(folds.split(np.zeros(len(labels)), labels))


def cut_folds(labels: Labels, seed: int) -> list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
    """Cut training cases into the folds a method chooses a cut on.

    ``CUT_FOLDS`` of them, or as many as the rarer class has cases when it has fewer, so that
    every fold holds a case of each class; never fewer than two.
    """
    rarest = int(np.bincount(labels, minlength=2).min())
    folds = StratifiedKFold(
        n_splits=max(2, min(CUT_FOLDS, rarest)), shuffle=True, random_state=seed
    )
    return list(folds.split(np.zeros(len(labels)), labels))


def choose[Candidate](
    candidates: Sequence[Candidate],
    evaluate: Callable[[Candidate, npt.NDArray[np.intp], npt.NDArray[np.intp]], float],
    labels: Labels,
    seed: int,
) -> Candidate:
    """Return the candidate with the best mean of ``evaluate`` over the inner folds.

    Of several best candidates, the first one listed is returned.
    """
    folds = inner_folds(labels, seed)
    means = [float(np.mean([evaluate(c, a, b) for a, b in folds])) for c in candidates]
    return candidates[int(np.argmax(means))]


def mcc(tp: int, fp: int, fn: int, tn: int) -> float:
    """Matthews correlation coefficient; 0 when a row or a column of the table is empty."""
    denominator = float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)
    if denominator == 0:
        return 0.0
    return (float(tp) * float(tn) - float(fp) * float(fn)) / float(np.sqrt(denominator))


def best_cut(scores: npt.NDArray[np.float64], labels: Labels) -> float:
    """Return the cut ``b`` for which "class 1 when the score is above ``b``" has the best MCC.

    The cuts tried are 0, the midpoints between two neighbouring distinct scores, and one cut
    below and one above every score. Of several best cuts, the nearest to 0 is returned, and of
    two as near, the lower.
    """
    distinct = np.unique(scores)
    cuts = np.concatenate(
        [[0.0, distinct[0] - 1.0, distinct[-1] + 1.0], (distinct[:-1] + distinct[1:]) / 2]
    )
    order = np.argsort(scores)
    ranked = scores[order]
    positives_up_to = np.concatenate([[0], np.cumsum(labels[order] == 1)])
    below = np.searchsorted(ranked, cuts, side="right")  # cases with score <= cut
    fn = positives_up_to[below]
    tn = below - fn
    tp = int(positives_up_to[-1]) - fn
    fp = (len(scores) - below) - tp
    values = np.array(
        [mcc(int(a), int(b), int(c), int(d)) for a, b, c, d in zip(tp, fp, fn, tn, strict=True)]
    )
    best = np.flatnonzero(values == values.max())
    nearest = best[np.lexsort((cuts[best], np.abs(cuts[best])))[0]]
    return float(cuts[nearest])


def _hcbr(train: sp.csr_matrix, labels: Labels, policy: str, epochs: int) -> HCBRClassifier:
    model = HCBRClassifier(support_policy=policy, epochs=epochs, order="given", random_state=0)
    return model.fit(train, labels)


def _timed(answer: Callable[[], Answer]) -> Answer:
    """Run an arm, counting its seconds and the fits that did not converge.

    Any other warning is given again once the arm is done.
    """
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        result = answer()
    seconds = time.perf_counter() - start
    unconverged = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    for w in caught:
        if not issubclass(w.category, ConvergenceWarning):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return Answer(
        result.predicted.astype(np.int8),
        result.score.astype(np.float64),
        result.choice,
        unconverged,
        seconds,
    )


def _logistic(alpha: float) -> LogisticRegression:
    return LogisticRegression(alpha=alpha, solver="lbfgs", max_iter=1000)


ScoreOf = Callable[[Any, Labels, Any], npt.NDArray[np.float64]]
Rows = Callable[[Any, Any], Any]


def _with_cut(
    score_of: ScoreOf,
    train: Any,
    labels: Labels,
    test: Any,
    seed: int,
    rows: Rows,
    choice: str = "",
) -> Answer:
    """Answer class 1 above a cut chosen on the training cases.

    ``score_of(cases, labels, others)`` fits on ``cases`` and scores ``others``. Each training
    case is scored by a fit on the folds of ``cut_folds`` that do not hold it, and the cut is
    the one with the best MCC on those scores. The scores of the cases to answer come from a
    fit on all the training cases.

    The choice recorded ends with ``inner_share``: the share of the training cases whose
    held-out score is above the cut. Next to the share of the cases answered class 1, it shows
    a cut that did not carry over from the inner fits to the final one.
    """
    held_out = np.zeros(len(labels))
    for a, b in cut_folds(labels, seed):
        held_out[b] = score_of(rows(train, a), labels[a], rows(train, b))
    cut = best_cut(held_out, labels)
    above = float(np.mean(held_out > cut))
    score = score_of(train, labels, test)
    return Answer(
        (score > cut).astype(np.int8), score, f"{choice}cut={cut!r},inner_share={above:.4f}"
    )


def _hcbr_score(train: Any, labels: Labels, test: Any) -> npt.NDArray[np.float64]:
    support: npt.NDArray[np.float64] = _hcbr(
        train, labels, *HCBR_SETTINGS["hcbr"]
    ).decision_function(test)
    return support


def _log_odds(model: BernoulliNB, cases: Any) -> npt.NDArray[np.float64]:
    """Return the log-odds of class 1.

    Not the probability: with many features it rounds to exactly 0 or 1, and the cases it
    rounds together lose their order.
    """
    joint = model.predict_joint_log_proba(cases)
    odds: npt.NDArray[np.float64] = joint[:, 1] - joint[:, 0]
    return odds


def _bayes_score(train: Any, labels: Labels, test: Any) -> npt.NDArray[np.float64]:
    return _log_odds(BernoulliNB().fit(train, labels), test)


def _margin(model: LGBMClassifier, cases: Any) -> npt.NDArray[np.float64]:
    """Return the sum of the trees, which the probability is a rounding of."""
    return np.asarray(model.predict(cases, raw_score=True), dtype=np.float64)


def _boosted_score(seed: int) -> ScoreOf:
    return lambda train, labels, test: _margin(_boosted(seed).fit(train, labels), test)


def _choose_penalty(
    build: Callable[[float], Any], train: Any, labels: Labels, seed: int, rows: Rows
) -> float:
    def evaluate(alpha: float, a: npt.NDArray[np.intp], b: npt.NDArray[np.intp]) -> float:
        model = build(alpha).fit(rows(train, a), labels[a])
        return float(roc_auc_score(labels[b], model.decision_function(rows(train, b))))

    return choose(LR_GRID, evaluate, labels, seed)


def _fit_logistic(
    build: Callable[[float], Any], train: Any, labels: Labels, test: Any, seed: int, rows: Rows
) -> Answer:
    alpha = _choose_penalty(build, train, labels, seed, rows)
    model = build(alpha).fit(train, labels)
    return Answer(model.predict(test), model.decision_function(test), f"alpha={alpha}")


def _fit_logistic_with_cut(
    build: Callable[[float], Any], train: Any, labels: Labels, test: Any, seed: int, rows: Rows
) -> Answer:
    """Choose the penalty as ``lr`` does, then the cut at that penalty."""
    alpha = _choose_penalty(build, train, labels, seed, rows)

    def score_of(cases: Any, their_labels: Labels, others: Any) -> npt.NDArray[np.float64]:
        scores: npt.NDArray[np.float64] = (
            build(alpha).fit(cases, their_labels).decision_function(others)
        )
        return scores

    return _with_cut(score_of, train, labels, test, seed, rows, f"alpha={alpha},")


def _boosted(seed: int) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=TREES,
        random_state=seed,
        n_jobs=1,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )


def set_arms(
    train: Any, labels: Labels, test: Any, seed: int, arms: Sequence[str] = SET_ARMS
) -> dict[str, Answer]:
    """Answer cases that are sets of features with each of ``arms``.

    ``train`` and ``test`` are sparse: the features of a case are the columns its row lists. The
    training cases are taken in the order given.
    """
    train, test = as_matrix(train), as_matrix(test)
    answers: dict[str, Answer] = {}

    def hcbr_answer(policy: str, epochs: int) -> Answer:
        model = _hcbr(train, labels, policy, epochs)
        return Answer(model.predict(test), model.decision_function(test))

    def take(cases: Any, rows: Any) -> Any:
        return cases[rows]

    def bayes_answer() -> Answer:
        model = BernoulliNB().fit(train, labels)
        return Answer(model.predict(test), _log_odds(model, test))

    def boosted_answer() -> Answer:
        model = _boosted(seed).fit(train, labels)
        return Answer(np.asarray(model.predict(test)), _margin(model, test))

    with_cut: dict[str, Callable[[], Answer]] = {
        "hcbr_cut": lambda: _with_cut(_hcbr_score, train, labels, test, seed, take),
        "nb_cut": lambda: _with_cut(_bayes_score, train, labels, test, seed, take),
        "lr_cut": lambda: _fit_logistic_with_cut(_logistic, train, labels, test, seed, take),
        "gbt_cut": lambda: _with_cut(_boosted_score(seed), train, labels, test, seed, take),
    }

    for arm in arms:
        if arm in HCBR_SETTINGS:
            policy, epochs = HCBR_SETTINGS[arm]
            answers[arm] = _timed(lambda p=policy, e=epochs: hcbr_answer(p, e))  # type: ignore[misc]
        elif arm in with_cut:
            answers[arm] = _timed(with_cut[arm])
        elif arm == "nb":
            answers[arm] = _timed(bayes_answer)
        elif arm == "lr":
            answers[arm] = _timed(lambda: _fit_logistic(_logistic, train, labels, test, seed, take))
        elif arm == "gbt":
            answers[arm] = _timed(boosted_answer)
        else:
            raise ValueError(f"unknown arm {arm!r}")
    return answers


def split_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return the columns of numbers and the other columns, which are categories."""
    numbers = [
        str(c)
        for c in frame.columns
        if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])
    ]
    return numbers, [str(c) for c in frame.columns if str(c) not in numbers]


def as_text(column: pd.Series[Any]) -> npt.NDArray[np.object_]:
    """Return a column of categories as text, with None for a missing value.

    The text of a category does not depend on the other rows: a category of whole numbers is
    written the same whether or not the column has missing values among the rows given.
    """
    if isinstance(column.dtype, pd.CategoricalDtype):
        names = np.array([*(str(c) for c in column.cat.categories), None], dtype=object)
        text: npt.NDArray[np.object_] = names[column.cat.codes.to_numpy()]  # code -1: missing
        return text
    absent = column.isna().tolist()
    return np.array(
        [None if gone else str(v) for v, gone in zip(column.tolist(), absent, strict=True)],
        dtype=object,
    )


def cells(frame: pd.DataFrame) -> npt.NDArray[np.object_]:
    """Return a table as the cells HCBR's encoder reads.

    Numbers stay numbers, a category becomes text so that it is never cut into intervals, and a
    missing value becomes None.
    """
    numbers, _ = split_columns(frame)
    table: npt.NDArray[np.object_] = np.empty((len(frame), frame.shape[1]), dtype=object)
    for j, name in enumerate(frame.columns):
        column = frame[name]
        if str(name) in numbers:
            table[:, j] = column.astype(object).where(column.notna(), None).to_numpy(dtype=object)
        else:
            table[:, j] = as_text(column)
    return table


def encode(
    train: npt.NDArray[np.object_], test: npt.NDArray[np.object_], bins: int | None
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Turn two tables into sets of features, with the encoder learned on the first."""
    encoder = FeatureSetEncoder(n_bins=bins).fit(train)
    return as_matrix(encoder.transform(train)), as_matrix(encoder.transform(test))


def _plain(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename the columns ``c0, c1, ...`` and write categories as text.

    A missing category gets a value of its own; a missing number stays missing.
    """
    numbers, _ = split_columns(frame)
    plain = {}
    for j, name in enumerate(frame.columns):
        column = frame[name]
        if str(name) in numbers:
            plain[f"c{j}"] = column.astype(np.float64)
        else:
            text = as_text(column)
            plain[f"c{j}"] = pd.Series(
                np.where(text == None, "__missing__", text),  # noqa: E711 - element by element
                index=frame.index,
                dtype=object,
            )
    return pd.DataFrame(plain, index=frame.index)


def _raw_logistic(numbers: list[str], categories: list[str]) -> Callable[[float], Pipeline]:
    def build(alpha: float) -> Pipeline:
        columns = ColumnTransformer(
            [
                (
                    "numbers",
                    make_pipeline(
                        SimpleImputer(
                            strategy="median", add_indicator=True, keep_empty_features=True
                        ),
                        StandardScaler(),
                    ),
                    numbers,
                ),
                (
                    "categories",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist", min_frequency=RARE_CATEGORY
                    ),
                    categories,
                ),
            ]
        )
        return make_pipeline(columns, _logistic(alpha))

    return build


def _forest(numbers: list[str], categories: list[str], seed: int) -> Pipeline:
    columns = ColumnTransformer(
        [
            ("numbers", SimpleImputer(strategy="median", keep_empty_features=True), numbers),
            (
                "categories",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categories,
            ),
        ]
    )
    forest = RandomForestClassifier(n_estimators=FOREST_TREES, random_state=seed, n_jobs=1)
    return make_pipeline(columns, forest)


def _for_boosting(
    train: pd.DataFrame, test: pd.DataFrame, categories: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give categories the type the boosted trees split natively.

    The values are those of the training table; another value in the table to answer is missing.
    """
    train, test = train.copy(), test.copy()
    for name in categories:
        values = sorted(train[name].unique())
        known = pd.CategoricalDtype(values)
        train[name] = train[name].astype(known)
        test[name] = test[name].where(test[name].isin(values)).astype(known)
    return train, test


def table_arms(
    train: pd.DataFrame,
    labels: Labels,
    test: pd.DataFrame,
    seed: int,
    arms: Sequence[str] = TABLE_ARMS,
) -> dict[str, Answer]:
    """Answer the rows of a table with each of ``arms``.

    The training rows are taken in the order given. HCBR and the baselines ``nb`` and ``lr`` see
    the same sets of features: one per category, and one per interval of a column of numbers,
    with the intervals learned on the training rows.
    """
    unknown = sorted(set(arms) - set(TABLE_ARMS))
    if unknown:
        raise ValueError(f"unknown arms {unknown}")
    train_cells, test_cells = cells(train), cells(test)
    encoded: dict[int | None, tuple[sp.csr_matrix, sp.csr_matrix]] = {}

    def sets(bins: int | None) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        if bins not in encoded:
            encoded[bins] = encode(train_cells, test_cells, bins)
        return encoded[bins]

    answers: dict[str, Answer] = {}
    shared = [arm for arm in arms if arm in SET_ARMS and arm not in ("gbt", "gbt_cut")]
    if shared:
        answers.update(set_arms(*_around(sets(BINS), labels), seed, shared))

    def other_encoding(bins: int | None) -> Answer:
        model = _hcbr(sets(bins)[0], labels, *HCBR_SETTINGS["hcbr"])
        return Answer(model.predict(sets(bins)[1]), model.decision_function(sets(bins)[1]))

    def chosen() -> Answer:
        def evaluate(
            candidate: tuple[int, int], a: npt.NDArray[np.intp], b: npt.NDArray[np.intp]
        ) -> float:
            bins, epochs = candidate
            model = _hcbr(sets(bins)[0][a], labels[a], "all_cases", epochs)
            return float(roc_auc_score(labels[b], model.decision_function(sets(bins)[0][b])))

        bins, epochs = choose(HCBR_GRID, evaluate, labels, seed)
        model = _hcbr(sets(bins)[0], labels, "all_cases", epochs)
        return Answer(
            model.predict(sets(bins)[1]),
            model.decision_function(sets(bins)[1]),
            f"bins={bins},epochs={epochs}",
        )

    for arm, bins in (("hcbr_raw", None), ("hcbr_b4", OTHER_BINS[0]), ("hcbr_b64", OTHER_BINS[1])):
        if arm in arms:
            answers[arm] = _timed(lambda b=bins: other_encoding(b))  # type: ignore[misc]
    if "hcbr_cv" in arms:
        answers["hcbr_cv"] = _timed(chosen)

    if {"lr_raw", "rf", "gbt", "gbt_cut"} & set(arms):
        plain_train, plain_test = _plain(train), _plain(test)
        numbers, categories = split_columns(plain_train)

        def forest_answer() -> Answer:
            model = _forest(numbers, categories, seed).fit(plain_train, labels)
            return Answer(model.predict(plain_test), model.predict_proba(plain_test)[:, 1])

        def boosted_answer() -> Answer:
            a, b = _for_boosting(plain_train, plain_test, categories)
            model = _boosted(seed).fit(a, labels)
            return Answer(np.asarray(model.predict(b)), _margin(model, b))

        def boosted_cut_answer() -> Answer:
            a, b = _for_boosting(plain_train, plain_test, categories)
            return _with_cut(
                _boosted_score(seed), a, labels, b, seed, lambda frame, i: frame.iloc[i]
            )

        if "lr_raw" in arms:
            answers["lr_raw"] = _timed(
                lambda: _fit_logistic(
                    _raw_logistic(numbers, categories),
                    plain_train,
                    labels,
                    plain_test,
                    seed,
                    lambda frame, i: frame.iloc[i],
                )
            )
        if "rf" in arms:
            answers["rf"] = _timed(forest_answer)
        if "gbt" in arms:
            answers["gbt"] = _timed(boosted_answer)
        if "gbt_cut" in arms:
            answers["gbt_cut"] = _timed(boosted_cut_answer)
    return {arm: answers[arm] for arm in arms}


def _around(
    pair: tuple[sp.csr_matrix, sp.csr_matrix], labels: Labels
) -> tuple[sp.csr_matrix, Labels, sp.csr_matrix]:
    return pair[0], labels, pair[1]
