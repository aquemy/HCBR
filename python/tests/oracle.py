"""The model, transcribed from its definitions with sets and loops.

Deliberately naive: it shares no code and no data structure with the library, so that agreeing
with it means something. Every function follows one definition of the paper.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Oracle:
    cases: list[frozenset[int]]
    labels: list[int]
    elements: list[frozenset[int]]
    mu: tuple[list[float], list[float]]
    mistakes: list[int]
    # Smallest |support| met while training. Near zero, the sign of the support (and with it
    # the whole course of training) depends on the last bit of a sum.
    margin: float = float("inf")

    @property
    def prevalence(self) -> float:
        return sum(self.labels) / len(self.labels)


def partition(cases: list[frozenset[int]]) -> list[frozenset[int]]:
    """Features grouped by the set of cases they occur in, ordered by smallest feature."""
    occurs_in: dict[int, frozenset[int]] = {}
    for feature in sorted(set().union(*cases)) if cases else []:
        occurs_in[feature] = frozenset(c for c, case in enumerate(cases) if feature in case)
    groups: dict[frozenset[int], set[int]] = {}
    for feature, where in occurs_in.items():
        groups.setdefault(where, set()).add(feature)
    return sorted((frozenset(g) for g in groups.values()), key=min)


def intrinsic_strength(
    cases: list[frozenset[int]],
    labels: list[int],
    elements: list[frozenset[int]],
    policy: str,
) -> tuple[list[float], list[float]]:
    universe = len(set().union(*cases)) if cases else 0
    strength: tuple[list[float], list[float]] = ([], [])
    for label in (0, 1):
        # n_l(e): cases of class l that contain e.
        count = [
            sum(1 for case, y in zip(cases, labels, strict=True) if y == label and e <= case)
            for e in elements
        ]

        def in_case(k: int, case: frozenset[int], count: list[int] = count) -> float:
            """S-bar_l(e_k, x): the share of x's class-l evidence that e_k holds."""
            total = sum(count[j] * len(case & elements[j]) for j in range(len(elements)))
            return count[k] * len(case & elements[k]) / total if total else 0.0

        for k, e in enumerate(elements):
            support = [
                case
                for case, y in zip(cases, labels, strict=True)
                if e <= case and (policy == "all_cases" or y == label)
            ]
            strength[label].append(len(e) / universe * sum(in_case(k, x) for x in support))
    return strength


def normalized(strength: tuple[list[float], list[float]]) -> tuple[list[float], list[float]]:
    out: tuple[list[float], list[float]] = ([], [])
    for label in (0, 1):
        total = sum(strength[label])
        out[label].extend(v / total if total > 0 else v for v in strength[label])
    return out


def support(model: Oracle, x: frozenset[int]) -> tuple[float, float, int]:
    """(toward 0, toward 1, number of features of x in no element)."""
    toward = [0.0, 0.0]
    known = 0
    for k, e in enumerate(model.elements):
        shared = len(x & e)
        known += shared
        if shared:
            for label in (0, 1):
                toward[label] += shared / len(x) * model.mu[label][k]
    return toward[0], toward[1], len(x) - known


def fit(
    cases: list[frozenset[int]], labels: list[int], *, policy: str = "all_cases", epochs: int = 1
) -> Oracle:
    elements = partition(cases)
    mu = normalized(intrinsic_strength(cases, labels, elements, policy))
    model = Oracle(cases=cases, labels=labels, elements=elements, mu=mu, mistakes=[])
    for _ in range(epochs):
        wrong = 0
        for x, y in zip(cases, labels, strict=True):
            toward_0, toward_1, _ = support(model, x)
            model.margin = min(model.margin, abs(toward_1 - toward_0))
            predicted = 1 if toward_1 - toward_0 > 0 else 0
            if predicted == y:
                continue
            wrong += 1
            for k, e in enumerate(elements):
                if e <= x and x:
                    step = len(e) / len(x) * abs(mu[1][k] - mu[0][k])
                    mu[y][k] += step
                    mu[1 - y][k] -= step
        model.mistakes.append(wrong)
        if wrong == 0:
            break
    return model
