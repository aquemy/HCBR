#include <hcbr/detail/random.hpp>
#include <hcbr/partition.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/trainer.hpp>
#include <hcbr/types.hpp>

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hcbr {

std::vector<std::size_t> train(const Partition& partition, std::span<const Label> labels,
                               PerClass& mu, const TrainOptions& options, std::uint64_t seed) {
    const std::size_t case_count = partition.case_count();
    assert(labels.size() == case_count);
    assert(mu[0].size() == partition.size() && mu[1].size() == partition.size());

    // w(e, x) = |e| / |x| for a training case, which contains each of its elements entirely.
    // The numerator is kept per element and |x| per case, so that an epoch reads three flat arrays.
    std::vector<double> cardinality(partition.size());
    for (std::size_t e = 0; e < cardinality.size(); ++e) {
        cardinality[e] =
            static_cast<double>(partition.cardinality(ElementId{static_cast<std::uint32_t>(e)}));
    }
    std::vector<double> case_size(case_count, 0.0);
    std::vector<std::uint32_t> order(case_count);
    for (std::size_t c = 0; c < case_count; ++c) {
        order[c] = static_cast<std::uint32_t>(c);
        for (const ElementId e : partition.elements(CaseId{order[c]})) {
            case_size[c] += cardinality[e.index()];
        }
    }

    std::vector<double>& negative = mu[index(Label::negative)];
    std::vector<double>& positive = mu[index(Label::positive)];
    detail::SplitMix64 rng{seed};
    std::vector<std::size_t> mistakes_per_epoch;

    for (std::size_t epoch = 0; epoch < options.epochs; ++epoch) {
        if (options.order == VisitOrder::shuffled) {
            detail::shuffle(std::span<std::uint32_t>{order}, rng);
        }
        std::size_t mistakes = 0;
        for (const std::uint32_t c : order) {
            const std::span<const ElementId> elements = partition.elements(CaseId{c});

            double support = 0.0;
            for (const ElementId e : elements) {
                const std::size_t i = e.index();
                support += cardinality[i] / case_size[c] * (positive[i] - negative[i]);
            }
            const Label predicted = support > 0.0 ? Label::positive : Label::negative;
            if (predicted == labels[c]) {
                continue;
            }

            ++mistakes;
            std::vector<double>& right = mu[index(labels[c])];
            std::vector<double>& wrong = mu[index(predicted)];
            for (const ElementId e : elements) {
                const std::size_t i = e.index();
                const double step =
                    cardinality[i] / case_size[c] * std::abs(positive[i] - negative[i]);
                right[i] += step;
                wrong[i] -= step;
            }
        }
        mistakes_per_epoch.push_back(mistakes);
        if (mistakes == 0) {
            break;
        }
    }
    return mistakes_per_epoch;
}

} // namespace hcbr
