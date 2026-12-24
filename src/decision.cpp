#include <hcbr/decision.hpp>
#include <hcbr/error.hpp>
#include <hcbr/types.hpp>

#include <cstddef>
#include <limits>
#include <string>

namespace hcbr {

namespace {

/// False for a NaN, which no comparison accepts.
bool within(double value, double low, double high) noexcept {
    return value >= low && value <= high;
}

} // namespace

Result<void> validate(const DecisionRule& rule) {
    for (std::size_t l = 0; l < label_count; ++l) {
        if (!within(rule.eta[l], 0.0, std::numeric_limits<double>::infinity())) {
            return fail(Errc::invalid_argument,
                        "eta[" + std::to_string(l) + "] must be at least 0");
        }
        if (!within(rule.eta_bar[l], 0.0, 1.0)) {
            return fail(Errc::invalid_argument,
                        "eta_bar[" + std::to_string(l) + "] must be between 0 and 1");
        }
        if (index(rule.otherwise[l]) >= label_count) {
            return fail(Errc::invalid_argument,
                        "otherwise[" + std::to_string(l) + "] is not one of the two classes");
        }
    }
    if (!within(rule.max_discretionary_share, 0.0, 1.0)) {
        return fail(Errc::invalid_argument, "max_discretionary_share must be between 0 and 1");
    }
    return {};
}

Decision decide(const Support& support, const DecisionRule& rule, double prevalence,
                double draw) noexcept {
    // (R2), first branch: is x in F_1? The share test is D_x / |x| <= delta without the division,
    // so that a case without features does not divide by zero.
    const bool consulted = support.known() >= rule.min_known &&
                           static_cast<double>(support.discretionary) <=
                               rule.max_discretionary_share * static_cast<double>(support.size);
    if (!consulted) {
        return {.label = draw < prevalence ? Label::positive : Label::negative,
                .basis = Basis::prevalence_draw};
    }

    // (R1): the sign of s(x) says which class the case leans to; a support of exactly 0 leans to
    // the negative class.
    const Label leaning = support.net > 0.0 ? Label::positive : Label::negative;
    const std::size_t l = index(leaning);
    const std::size_t other = 1 - l;

    // C_l: s^(l) > max(eta-bar_l / (1 - eta-bar_l) * s^(other), eta_l). The first term is
    // multiplied through by (1 - eta-bar_l), which is not negative, so that eta-bar_l = 1 needs no
    // special case.
    const bool enough = support.toward[l] > rule.eta[l];
    const bool dominant =
        (1.0 - rule.eta_bar[l]) * support.toward[l] > rule.eta_bar[l] * support.toward[other];
    if (enough && dominant) {
        return {.label = leaning, .basis = Basis::constraint_met};
    }
    return {.label = rule.otherwise[l], .basis = Basis::constraint_not_met};
}

} // namespace hcbr
