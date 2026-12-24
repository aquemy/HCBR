#include <hcbr/parallel.hpp>
#include <hcbr/partition.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/types.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

namespace hcbr {

namespace {

/// Items handed to a thread at a time: a small share of the whole, so that a few long rows do not
/// leave the other threads idle.
std::size_t block_for(std::size_t count, std::size_t threads) {
    return std::max<std::size_t>(1, count / (thread_count(threads) * 16));
}

} // namespace

PerClass intrinsic_strength(const Partition& partition, std::span<const Label> labels,
                            SupportPolicy policy, std::size_t threads) {
    assert(labels.size() == partition.case_count());
    const std::size_t element_count = partition.size();
    const std::size_t case_count = partition.case_count();
    // Each of the three passes writes, for item i, the slots of item i only: the passes can be
    // split between threads in any way without changing a bit of the result.
    const std::size_t element_block = block_for(element_count, threads);
    const std::size_t case_block = block_for(case_count, threads);

    // mass[l][e] = n_l(e) |e|: the numerator of S-bar^(l)(e, x), which does not depend on x.
    // For a case of the training set, x contains e entirely, so |x n e| = |e|.
    PerClass mass;
    for (auto& values : mass) {
        values.assign(element_count, 0.0);
    }
    parallel_for(element_count, threads, element_block,
                 [&](std::size_t first, std::size_t last, std::size_t) {
                     for (std::size_t i = first; i < last; ++i) {
                         const ElementId e{static_cast<std::uint32_t>(i)};
                         std::array<std::size_t, label_count> containing{};
                         for (const CaseId c : partition.cases(e)) {
                             ++containing[index(labels[c.index()])];
                         }
                         const auto size = static_cast<double>(partition.cardinality(e));
                         for (std::size_t l = 0; l < label_count; ++l) {
                             mass[l][i] = static_cast<double>(containing[l]) * size;
                         }
                     }
                 });

    // inverse[l][x] = 1 / sum over e in x of mass[l][e], the denominator of S-bar^(l)(., x).
    // The sum is 0 when no case of class l meets x; every numerator is then 0 too, and the
    // quotient is taken as 0.
    PerClass inverse;
    for (auto& values : inverse) {
        values.assign(case_count, 0.0);
    }
    parallel_for(case_count, threads, case_block,
                 [&](std::size_t first, std::size_t last, std::size_t) {
                     for (std::size_t i = first; i < last; ++i) {
                         std::array<double, label_count> total{};
                         const CaseId c{static_cast<std::uint32_t>(i)};
                         for (const ElementId e : partition.elements(c)) {
                             for (std::size_t l = 0; l < label_count; ++l) {
                                 total[l] += mass[l][e.index()];
                             }
                         }
                         for (std::size_t l = 0; l < label_count; ++l) {
                             inverse[l][i] = total[l] > 0.0 ? 1.0 / total[l] : 0.0;
                         }
                     }
                 });

    // S^(l)(e) = |e| / |F| * mass[l][e] * sum of inverse[l][x] over the cases the policy selects.
    PerClass strength;
    for (auto& values : strength) {
        values.assign(element_count, 0.0);
    }
    const auto universe = static_cast<double>(partition.universe());
    parallel_for(
        element_count, threads, element_block,
        [&](std::size_t first, std::size_t last, std::size_t) {
            for (std::size_t i = first; i < last; ++i) {
                const ElementId e{static_cast<std::uint32_t>(i)};
                std::array<double, label_count> sum{};
                for (const CaseId c : partition.cases(e)) {
                    for (std::size_t l = 0; l < label_count; ++l) {
                        if (policy == SupportPolicy::all_cases || index(labels[c.index()]) == l) {
                            sum[l] += inverse[l][c.index()];
                        }
                    }
                }
                const double share = static_cast<double>(partition.cardinality(e)) / universe;
                for (std::size_t l = 0; l < label_count; ++l) {
                    strength[l][i] = share * mass[l][i] * sum[l];
                }
            }
        });
    return strength;
}

PerClass normalized(PerClass strength) {
    for (auto& values : strength) {
        const double total = std::accumulate(values.begin(), values.end(), 0.0);
        if (total > 0.0) {
            for (double& value : values) {
                value /= total;
            }
        }
    }
    return strength;
}

} // namespace hcbr
