#include <hcbr/dataset.hpp>
#include <hcbr/decision.hpp>
#include <hcbr/detail/random.hpp>
#include <hcbr/error.hpp>
#include <hcbr/model.hpp>
#include <hcbr/partition.hpp>
#include <hcbr/projection.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/trainer.hpp>
#include <hcbr/types.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <utility>

namespace hcbr {

namespace {

/// A number in [0, 1) that depends on the seed and on the features of the case, and on nothing
/// else: not on the order cases are presented in, nor on how many were classified before.
double draw_for(std::uint64_t seed, std::span<const FeatureId> x) noexcept {
    std::uint64_t state = detail::mix(seed ^ 0x9E3779B97F4A7C15ULL);
    for (const FeatureId f : x) {
        state = detail::mix(state ^ f.value());
    }
    return detail::unit_interval(detail::mix(state ^ x.size()));
}

} // namespace

Result<Model> Model::fit(const CaseSet& cases, const FitOptions& options) {
    if (cases.empty()) {
        return fail(Errc::invalid_argument, "a model cannot be fitted on an empty set of cases");
    }
    auto partition = Partition::build(cases);
    if (!partition) {
        return std::unexpected<Error>{std::move(partition).error()};
    }

    Model model;
    model.partition_ = std::move(*partition);
    model.labels_.assign(cases.labels().begin(), cases.labels().end());
    model.prevalence_ =
        static_cast<double>(cases.count(Label::positive)) / static_cast<double>(cases.size());
    model.options_ = options;
    model.mu_ = normalized(intrinsic_strength(model.partition_, model.labels_, options.support));
    model.mistakes_per_epoch_ =
        train(model.partition_, model.labels_, model.mu_, options.training, options.seed);
    return model;
}

Support Model::support(std::span<const FeatureId> x, Projector& projector) const {
    const Projection projection = projector.project(partition_, x);
    Support support;
    support.size = projection.size;
    support.discretionary = projection.discretionary;

    const auto size = static_cast<double>(projection.size);
    const std::span<const double> negative = mu(Label::negative);
    const std::span<const double> positive = mu(Label::positive);
    for (const Overlap& overlap : projection.overlaps) {
        const std::size_t e = overlap.element.index();
        const double weight = static_cast<double>(overlap.count) / size;
        support.toward[index(Label::negative)] += weight * negative[e];
        support.toward[index(Label::positive)] += weight * positive[e];
        // Accumulated on its own, in the same order and with the same operations as training, so
        // that a training case gets here the very number training decided on.
        support.net += weight * (positive[e] - negative[e]);
    }
    return support;
}

Prediction Model::predict(std::span<const FeatureId> x, const DecisionRule& rule,
                          Projector& projector) const {
    Prediction prediction;
    prediction.support = support(x, projector);
    const Decision decision =
        decide(prediction.support, rule, prevalence_, draw_for(options_.seed, x));
    prediction.label = decision.label;
    prediction.basis = decision.basis;
    return prediction;
}

} // namespace hcbr
