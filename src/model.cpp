#include <hcbr/csr.hpp>
#include <hcbr/dataset.hpp>
#include <hcbr/decision.hpp>
#include <hcbr/detail/random.hpp>
#include <hcbr/error.hpp>
#include <hcbr/model.hpp>
#include <hcbr/parallel.hpp>
#include <hcbr/partition.hpp>
#include <hcbr/projection.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/trainer.hpp>
#include <hcbr/types.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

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

Result<Model> Model::fit(const CaseSet& cases, const FitOptions& options, std::size_t threads) {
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
    model.options_ = options;
    model.mu_ =
        normalized(intrinsic_strength(model.partition_, model.labels_, options.support, threads));
    model.mistakes_per_epoch_ =
        train(model.partition_, model.labels_, model.mu_, options.training, options.seed);
    model.derive();
    return model;
}

Result<Model> Model::from_parts(Partition partition, PerClass mu, std::vector<Label> labels,
                                const FitOptions& options,
                                std::vector<std::size_t> mistakes_per_epoch) {
    if (labels.empty()) {
        return fail(Errc::invalid_model, "a model has at least one training case");
    }
    if (labels.size() != partition.case_count()) {
        return fail(Errc::invalid_model, std::to_string(labels.size()) + " labels for " +
                                             std::to_string(partition.case_count()) + " cases");
    }
    if (std::ranges::any_of(labels, [](Label l) { return index(l) >= label_count; })) {
        return fail(Errc::invalid_model, "a label is not one of the two classes");
    }
    for (const auto& values : mu) {
        if (values.size() != partition.size()) {
            return fail(Errc::invalid_model, std::to_string(values.size()) + " strengths for " +
                                                 std::to_string(partition.size()) + " elements");
        }
        if (!std::ranges::all_of(values, [](double v) { return std::isfinite(v); })) {
            return fail(Errc::invalid_model, "a strength is not a finite number");
        }
    }

    Model model;
    model.partition_ = std::move(partition);
    model.mu_ = std::move(mu);
    model.labels_ = std::move(labels);
    model.options_ = options;
    model.mistakes_per_epoch_ = std::move(mistakes_per_epoch);
    model.derive();
    return model;
}

void Model::derive() {
    const auto positive = std::ranges::count(labels_, Label::positive);
    prevalence_ = static_cast<double>(positive) / static_cast<double>(labels_.size());
    for (auto& counts : class_counts_) {
        counts.assign(partition_.size(), 0);
    }
    for (std::size_t c = 0; c < labels_.size(); ++c) {
        auto& counts = class_counts_[index(labels_[c])];
        for (const ElementId e : partition_.elements(CaseId{static_cast<std::uint32_t>(c)})) {
            ++counts[e.index()];
        }
    }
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

std::vector<Prediction> Model::predict_batch(const Csr<FeatureId>& cases, const DecisionRule& rule,
                                             std::size_t threads) const {
    std::vector<Prediction> predictions(cases.rows());
    // One projector per thread: a projector is scratch memory that `project` writes to.
    std::vector<Projector> projectors(std::min(thread_count(threads), cases.rows()));
    parallel_for(cases.rows(), projectors.size(), batch_block,
                 [&](std::size_t first, std::size_t last, std::size_t worker) {
                     for (std::size_t i = first; i < last; ++i) {
                         predictions[i] = predict(cases.row(i), rule, projectors[worker]);
                     }
                 });
    return predictions;
}

Explanation Model::explain(std::span<const FeatureId> x, const DecisionRule& rule,
                           Projector& projector) const {
    Explanation explanation;
    explanation.prediction = predict(x, rule, projector);

    // `predict` has just projected `x`; projecting again keeps this function independent of that,
    // at the cost of a second linear pass over the case.
    const Projection projection = projector.project(partition_, x);
    const auto size = static_cast<double>(projection.size);
    explanation.contributions.reserve(projection.overlaps.size());
    for (const Overlap& overlap : projection.overlaps) {
        const std::size_t e = overlap.element.index();
        Contribution contribution;
        contribution.element = overlap.element;
        contribution.shared = overlap.count;
        contribution.weight = static_cast<double>(overlap.count) / size;
        for (std::size_t l = 0; l < label_count; ++l) {
            contribution.mu[l] = mu_[l][e];
            contribution.cases[l] = class_counts_[l][e];
        }
        contribution.value =
            contribution.weight * (mu_[index(Label::positive)][e] - mu_[index(Label::negative)][e]);
        explanation.contributions.push_back(contribution);
    }
    // Stable, so that elements of equal weight keep the order the case meets them in.
    std::ranges::stable_sort(explanation.contributions, std::ranges::greater{},
                             [](const Contribution& c) { return std::abs(c.value); });
    return explanation;
}

std::vector<Neighbour> Model::nearest_cases(std::span<const FeatureId> x, std::size_t count,
                                            Projector& projector) const {
    const Projection projection = projector.project(partition_, x);
    const auto size = static_cast<double>(projection.size);

    // One pass over the cases of each element the case meets adds up what each training case
    // shares with it.
    const std::span<double> shared = projector.per_case(labels_.size());
    std::size_t visits = 0;
    for (const Overlap& overlap : projection.overlaps) {
        const double weight = static_cast<double>(overlap.count) / size;
        const std::span<const CaseId> cases = partition_.cases(overlap.element);
        visits += cases.size();
        for (const CaseId c : cases) {
            shared[c.index()] += weight;
        }
    }

    // A second pass picks the closest and puts the zeros back. `nearest` is a heap with the
    // farthest of the cases kept so far in front; once `count` cases are kept, `bar` is what
    // that one shares, and nothing below it is looked at twice.
    const auto closer = [](const Neighbour& a, const Neighbour& b) {
        return a.shared != b.shared ? a.shared > b.shared : a.id < b.id;
    };
    std::vector<Neighbour> nearest;
    nearest.reserve(std::min(count, labels_.size()));
    double bar = count == 0 ? std::numeric_limits<double>::infinity() : 0.0;
    const auto offer = [&](std::size_t c, double value) {
        const Neighbour candidate{
            .id = CaseId{static_cast<std::uint32_t>(c)}, .label = labels_[c], .shared = value};
        if (nearest.size() < count) {
            nearest.push_back(candidate);
            std::ranges::push_heap(nearest, closer);
        } else if (closer(candidate, nearest.front())) {
            std::ranges::pop_heap(nearest, closer);
            nearest.back() = candidate;
            std::ranges::push_heap(nearest, closer);
        }
        if (nearest.size() == count) {
            bar = nearest.front().shared;
        }
    };
    if (visits < labels_.size()) {
        // Few cases were touched: walk the same lists again. A case is read where it is first
        // met, with its whole sum, and is zero on the later visits. The work stays proportional
        // to the lists, whatever the size of the training set.
        for (const Overlap& overlap : projection.overlaps) {
            for (const CaseId c : partition_.cases(overlap.element)) {
                const double value = std::exchange(shared[c.index()], 0.0);
                if (value > 0.0 && value >= bar) {
                    offer(c.index(), value);
                }
            }
        }
    } else {
        // The lists are longer than the training set: one look at each training case is less.
        for (std::size_t c = 0; c < shared.size(); ++c) {
            const double value = std::exchange(shared[c], 0.0);
            if (value > 0.0 && value >= bar) {
                offer(c, value);
            }
        }
    }
    std::ranges::sort_heap(nearest, closer);
    return nearest;
}

} // namespace hcbr
