#ifndef HCBR_MODEL_HPP
#define HCBR_MODEL_HPP

#include <hcbr/dataset.hpp>
#include <hcbr/decision.hpp>
#include <hcbr/error.hpp>
#include <hcbr/partition.hpp>
#include <hcbr/projection.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/trainer.hpp>
#include <hcbr/types.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace hcbr {

struct FitOptions {
    /// Which cases an element's intrinsic strength is summed over.
    SupportPolicy support = SupportPolicy::all_cases;
    TrainOptions training;
    /// The only source of randomness: the visit order when it is shuffled, and the draws of the
    /// decision rule for cases the model is not consulted on. Same seed, same model, same answers.
    std::uint64_t seed = 0;
};

/// A decision together with the support it was made from.
struct Prediction {
    Label label = Label::negative;
    Basis basis = Basis::prevalence_draw;
    Support support;
};

/// A fitted classifier: the partition induced by the training cases, and the strength of each of
/// its elements toward each class.
class Model {
public:
    Model() = default;

    /// Builds the partition, computes the intrinsic strengths and adjusts them on the training
    /// set. Fails with `Errc::invalid_argument` on an empty training set, and with the errors of
    /// `Partition::build`.
    [[nodiscard]] static Result<Model> fit(const CaseSet& cases, const FitOptions& options = {});

    [[nodiscard]] const Partition& partition() const noexcept {
        return partition_;
    }

    /// `mu^(l)(e)` for every element, after training.
    [[nodiscard]] std::span<const double> mu(Label label) const noexcept {
        return mu_[index(label)];
    }

    /// The labels of the training cases.
    [[nodiscard]] std::span<const Label> labels() const noexcept {
        return labels_;
    }

    /// Share of positive cases in the training set.
    [[nodiscard]] double prevalence() const noexcept {
        return prevalence_;
    }

    [[nodiscard]] const FitOptions& options() const noexcept {
        return options_;
    }

    /// Misclassified training cases met in each epoch that ran.
    [[nodiscard]] std::span<const std::size_t> mistakes_per_epoch() const noexcept {
        return mistakes_per_epoch_;
    }

    /// The support of any case, with `w(e, x) = |x n e| / |x|`. Linear in the size of `x`.
    /// Precondition: the features of `x` are distinct.
    [[nodiscard]] Support support(std::span<const FeatureId> x, Projector& projector) const;

    /// Classifies a case with the rule (R2). The same case always gets the same answer: when the
    /// rule calls for a random draw, the draw is a function of the model's seed and of the case.
    /// Preconditions: the features of `x` are strictly increasing; `validate(rule)` succeeds.
    [[nodiscard]] Prediction predict(std::span<const FeatureId> x, const DecisionRule& rule,
                                     Projector& projector) const;

private:
    Partition partition_;
    PerClass mu_;
    std::vector<Label> labels_;
    double prevalence_ = 0.0;
    FitOptions options_;
    std::vector<std::size_t> mistakes_per_epoch_;
};

} // namespace hcbr

#endif // HCBR_MODEL_HPP
