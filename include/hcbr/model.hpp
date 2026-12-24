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

#include <array>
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

/// The part one element plays in the support of a case.
struct Contribution {
    ElementId element;
    std::uint32_t shared = 0; ///< `|x n e|`: features the case has in common with the element
    double weight = 0.0;      ///< `w(e, x) = |x n e| / |x|`
    std::array<double, label_count> mu{}; ///< `mu^(l)(e)`
    /// `w(e, x) (mu^(1)(e) - mu^(-1)(e))`. Positive speaks for the positive class; over all the
    /// elements of a case the values sum to `s(x)`.
    double value = 0.0;
    /// Training cases of each class that contain the element.
    std::array<std::size_t, label_count> cases{};
};

/// Why a case was classified the way it was.
struct Explanation {
    Prediction prediction;
    /// One entry per element the case meets, the largest `|value|` first.
    std::vector<Contribution> contributions;
};

/// A training case that shares elements with a case being explained.
struct Neighbour {
    CaseId id;
    Label label = Label::negative;
    /// Sum of `w(e, x)` over the elements the two cases have in common: the share of `x` that
    /// lies in elements this training case contains. Between 0 and 1.
    double shared = 0.0;

    [[nodiscard]] friend bool operator==(const Neighbour&, const Neighbour&) = default;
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

    /// Reassembles a model from its parts, as read from a file. Fails with `Errc::invalid_model`
    /// unless there is at least one case, one label per case, and one finite strength per element
    /// and class.
    [[nodiscard]] static Result<Model> from_parts(Partition partition, PerClass mu,
                                                  std::vector<Label> labels,
                                                  const FitOptions& options,
                                                  std::vector<std::size_t> mistakes_per_epoch);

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

    /// A prediction with the contribution of every element behind it.
    /// Same preconditions as `predict`.
    [[nodiscard]] Explanation explain(std::span<const FeatureId> x, const DecisionRule& rule,
                                      Projector& projector) const;

    /// The `count` training cases that share the most with `x`, the closest first (ties by case
    /// number). Cases that share nothing are never returned. Linear in the number of training
    /// cases. Precondition: the features of `x` are distinct.
    [[nodiscard]] std::vector<Neighbour>
    nearest_cases(std::span<const FeatureId> x, std::size_t count, Projector& projector) const;

private:
    /// Computes what is derived from the parts: prevalence and per-element class counts.
    void derive();

    Partition partition_;
    PerClass mu_;
    std::vector<Label> labels_;
    double prevalence_ = 0.0;
    FitOptions options_;
    std::vector<std::size_t> mistakes_per_epoch_;
    /// `class_counts_[index(l)][e]`: training cases of class `l` that contain element `e`.
    std::array<std::vector<std::uint32_t>, label_count> class_counts_;
};

} // namespace hcbr

#endif // HCBR_MODEL_HPP
