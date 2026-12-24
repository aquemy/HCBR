#ifndef HCBR_TESTS_REFERENCE_HPP
#define HCBR_TESTS_REFERENCE_HPP

// The model written straight from the paper's definitions, with sets and maps and no attempt at
// speed. It shares no code with the library; the tests compare the two.

#include <hcbr/strength.hpp>
#include <hcbr/types.hpp>

#include "support.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <random>
#include <vector>

namespace hcbr::test::reference {

using Features = std::vector<std::uint32_t>;

/// The elements of the partition: features grouped by the set of cases they occur in, ordered by
/// smallest feature.
[[nodiscard]] inline std::vector<Features> elements(const RawCases& cases) {
    std::map<std::uint32_t, std::vector<std::size_t>> occurs_in;
    for (std::size_t c = 0; c < cases.size(); ++c) {
        for (const auto feature : cases[c]) {
            occurs_in[feature].push_back(c);
        }
    }
    std::map<std::vector<std::size_t>, std::size_t> block_of;
    std::vector<Features> blocks;
    for (const auto& [feature, signature] : occurs_in) {
        const auto [entry, created] = block_of.try_emplace(signature, blocks.size());
        if (created) {
            blocks.emplace_back();
        }
        blocks[entry->second].push_back(feature);
    }
    return blocks;
}

/// `|a n b|` for two increasing lists.
[[nodiscard]] inline double common(const Features& a, const Features& b) {
    Features both;
    std::ranges::set_intersection(a, b, std::back_inserter(both));
    return static_cast<double>(both.size());
}

/// `|d^(l)(e)|`: the number of cases of class `l` that contain the element.
[[nodiscard]] inline double containing(const Features& element, const RawCases& cases,
                                       const std::vector<Label>& labels, Label l) {
    double count = 0;
    for (std::size_t c = 0; c < cases.size(); ++c) {
        if (labels[c] == l && std::ranges::includes(cases[c], element)) {
            count += 1;
        }
    }
    return count;
}

/// `S-bar^(l)(e, x)`, the first definition of the model selection section.
[[nodiscard]] inline double strength_in_case(const Features& element, const Features& x,
                                             const std::vector<Features>& partition,
                                             const RawCases& cases,
                                             const std::vector<Label>& labels, Label l) {
    double denominator = 0;
    for (const auto& other : partition) {
        denominator += containing(other, cases, labels, l) * common(x, other);
    }
    if (denominator == 0) {
        return 0;
    }
    return containing(element, cases, labels, l) * common(x, element) / denominator;
}

/// `S^(l)(e)` for every element and both classes.
[[nodiscard]] inline PerClass
intrinsic_strength(const RawCases& cases, const std::vector<Label>& labels, SupportPolicy policy) {
    const auto partition = elements(cases);
    double universe = 0;
    for (const auto& element : partition) {
        universe += static_cast<double>(element.size());
    }
    PerClass strength;
    for (const Label l : {Label::negative, Label::positive}) {
        for (const auto& element : partition) {
            double sum = 0;
            for (std::size_t c = 0; c < cases.size(); ++c) {
                const bool contains = std::ranges::includes(cases[c], element);
                const bool selected = policy == SupportPolicy::all_cases || labels[c] == l;
                if (contains && selected) {
                    sum += strength_in_case(element, cases[c], partition, cases, labels, l);
                }
            }
            strength[index(l)].push_back(static_cast<double>(element.size()) / universe * sum);
        }
    }
    return strength;
}

[[nodiscard]] inline PerClass normalized(PerClass strength) {
    for (auto& values : strength) {
        double total = 0;
        for (const double value : values) {
            total += value;
        }
        if (total > 0) {
            for (double& value : values) {
                value /= total;
            }
        }
    }
    return strength;
}

/// `s(x) = sum over e of |x n e| / |x| * (mu^(1)(e) - mu^(-1)(e))`, for any case.
[[nodiscard]] inline double support(const Features& x, const std::vector<Features>& partition,
                                    const PerClass& mu) {
    double s = 0;
    for (std::size_t e = 0; e < partition.size(); ++e) {
        const double weight = common(x, partition[e]) / static_cast<double>(x.size());
        s += weight * (mu[index(Label::positive)][e] - mu[index(Label::negative)][e]);
    }
    return s;
}

/// Algorithm 1, in the order the cases are given. Returns the mistakes of each epoch.
inline std::vector<std::size_t> train(const RawCases& cases, const std::vector<Label>& labels,
                                      PerClass& mu, std::size_t epochs) {
    const auto partition = elements(cases);
    std::vector<std::size_t> mistakes_per_epoch;
    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        std::size_t mistakes = 0;
        for (std::size_t c = 0; c < cases.size(); ++c) {
            const double s = cases[c].empty() ? 0.0 : support(cases[c], partition, mu);
            const Label predicted = s > 0 ? Label::positive : Label::negative;
            if (predicted == labels[c]) {
                continue;
            }
            ++mistakes;
            if (cases[c].empty()) {
                continue; // wrong, but with no element to correct
            }
            for (std::size_t e = 0; e < partition.size(); ++e) {
                const double weight =
                    common(cases[c], partition[e]) / static_cast<double>(cases[c].size());
                const double step = weight * std::abs(mu[index(Label::positive)][e] -
                                                      mu[index(Label::negative)][e]);
                mu[index(labels[c])][e] += step;
                mu[index(predicted)][e] -= step;
            }
        }
        mistakes_per_epoch.push_back(mistakes);
        if (mistakes == 0) {
            break;
        }
    }
    return mistakes_per_epoch;
}

/// Random cases over a small universe, with random labels.
struct Sample {
    RawCases cases;
    std::vector<Label> labels;
};

[[nodiscard]] inline Sample random_sample(std::mt19937_64& rng, std::size_t max_cases = 9) {
    const auto universe = 1 + (rng() % 20);
    const auto count = 1 + (rng() % max_cases);
    const auto density = 1 + (rng() % 9); // out of 10
    Sample sample;
    sample.cases.resize(count);
    for (auto& features : sample.cases) {
        for (std::uint32_t f = 0; f < universe; ++f) {
            if (rng() % 10 < density) {
                features.push_back(f);
            }
        }
        sample.labels.push_back(rng() % 2 == 0 ? Label::positive : Label::negative);
    }
    return sample;
}

} // namespace hcbr::test::reference

namespace hcbr::test {

/// The worked example of the paper: seven elements of sizes (2, 1, 2, 3, 1, 2, 3) on consecutive
/// features, three cases labelled (1, -1, 1).
///   x1 = e1 + e2 + e3 + e6,  x2 = e3 + e5 + e6 + e7,  x3 = e2 + e3 + e4 + e5.
[[nodiscard]] inline reference::Sample paper_example() {
    return {.cases = {{0, 1, 2, 3, 4, 9, 10}, {3, 4, 8, 9, 10, 11, 12, 13}, {2, 3, 4, 5, 6, 7, 8}},
            .labels = {Label::positive, Label::negative, Label::positive}};
}

} // namespace hcbr::test

#endif // HCBR_TESTS_REFERENCE_HPP
