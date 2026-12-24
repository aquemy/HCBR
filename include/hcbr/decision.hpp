#ifndef HCBR_DECISION_HPP
#define HCBR_DECISION_HPP

#include <hcbr/error.hpp>
#include <hcbr/types.hpp>

#include <array>
#include <cstddef>
#include <cstdint>

namespace hcbr {

/// The support of a case `x`: how much the training set speaks for each class.
struct Support {
    /// `toward[index(l)]` is `s^(l)(x) = sum over e of w(e, x) mu^(l)(e)`.
    std::array<double, label_count> toward{};
    /// `s(x) = sum over e of w(e, x) (mu^(1)(e) - mu^(-1)(e))`, the quantity whose sign decides.
    double net = 0.0;
    std::size_t size = 0;          ///< `|x|`
    std::size_t discretionary = 0; ///< `D_x`: features of `x` that occur in no training case

    /// `|x n F_X|`: features of `x` the training set knows.
    [[nodiscard]] std::size_t known() const noexcept {
        return size - discretionary;
    }
};

/// The decision rule (R2) of the paper and its hyper-parameters.
///
/// Arrays are indexed by `index(label)`: `[0]` is the negative class (the paper's -1), `[1]` the
/// positive one. With the default values the rule reduces to (R1), the sign of `s(x)`, for every
/// case that shares at least one feature with the training set.
struct DecisionRule {
    /// `eta_l >= 0`: the support toward `l` must exceed this for the constraint `C_l` to hold.
    std::array<double, label_count> eta{0.0, 0.0};

    /// `eta-bar_l` in [0, 1]: `C_l` also requires `s^(l) > eta-bar_l / (1 - eta-bar_l) *
    /// s^(other)`. When both supports are positive, that is "class `l` holds more than a share
    /// `eta-bar_l` of the total support". At 1 the constraint cannot hold.
    std::array<double, label_count> eta_bar{0.0, 0.0};

    /// `l_-1` and `l_1`: the answer when `s(x)` points to class `l` but `C_l` does not hold.
    /// This is where the burden of proof is set: `{negative, negative}` means "negative unless the
    /// evidence for positive passes `C_1`".
    std::array<Label, label_count> otherwise{Label::negative, Label::positive};

    /// The model is consulted only for cases with enough known features (the set `F_1`); for the
    /// others the answer is a draw from a Bernoulli law whose parameter is the prevalence of the
    /// positive class in the training set. The paper gives two definitions of "enough"; both can
    /// be set, and a case must satisfy both.
    ///
    /// `|x n F_X| >= min_known`. The default, 1, sends to the draw exactly the cases that share
    /// nothing with the training set, for which the model has no information at all.
    std::size_t min_known = 1;
    /// `D_x / |x| <= max_discretionary_share`, in [0, 1].
    double max_discretionary_share = 1.0;
};

/// `Errc::invalid_argument` when a hyper-parameter is outside the range documented above.
[[nodiscard]] Result<void> validate(const DecisionRule& rule);

/// Which branch of the rule produced a decision.
enum class Basis : std::uint8_t {
    constraint_met,     ///< the sign of `s(x)` and the constraint of that class agree
    constraint_not_met, ///< the constraint failed: the answer is `otherwise` for that class
    prevalence_draw,    ///< too few known features: the model was not consulted
};

struct Decision {
    Label label = Label::negative;
    Basis basis = Basis::prevalence_draw;

    [[nodiscard]] friend bool operator==(const Decision&, const Decision&) = default;
};

/// Applies the rule (R2) to a support.
///
/// `prevalence` is the share of positive cases in the training set and `draw` a number in [0, 1);
/// the two are used only when the case is outside `F_1`, and the answer is then positive when
/// `draw < prevalence`. The function is pure: the caller owns the randomness.
///
/// Precondition: `validate(rule)` succeeds.
[[nodiscard]] Decision decide(const Support& support, const DecisionRule& rule, double prevalence,
                              double draw) noexcept;

} // namespace hcbr

#endif // HCBR_DECISION_HPP
