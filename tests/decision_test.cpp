#include <hcbr/decision.hpp>
#include <hcbr/error.hpp>
#include <hcbr/types.hpp>

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <limits>

using hcbr::Basis;
using hcbr::Decision;
using hcbr::DecisionRule;
using hcbr::Errc;
using hcbr::Label;
using hcbr::Support;

namespace {

constexpr std::size_t neg = hcbr::index(Label::negative);
constexpr std::size_t pos = hcbr::index(Label::positive);

/// A support with the given values toward each class, on a case of `size` features of which
/// `discretionary` are unknown.
Support support(double toward_negative, double toward_positive, std::size_t size = 10,
                std::size_t discretionary = 0) {
    Support s;
    s.toward[neg] = toward_negative;
    s.toward[pos] = toward_positive;
    s.net = toward_positive - toward_negative;
    s.size = size;
    s.discretionary = discretionary;
    return s;
}

constexpr Decision positive_met{.label = Label::positive, .basis = Basis::constraint_met};
constexpr Decision negative_met{.label = Label::negative, .basis = Basis::constraint_met};

/// Applies a rule after checking that it is valid.
Decision apply(const Support& s, const DecisionRule& rule, double prevalence = 0.5,
               double draw = 0.0) {
    REQUIRE(hcbr::validate(rule).has_value());
    return hcbr::decide(s, rule, prevalence, draw);
}

} // namespace

TEST_CASE("with the default rule, the sign of the support decides", "[decision]") {
    const DecisionRule rule;
    CHECK(apply(support(0.2, 0.5), rule) == positive_met);
    CHECK(apply(support(0.5, 0.2), rule) == negative_met);
    CHECK(apply(support(0.3, 0.3), rule).label == Label::negative); // a tie is not positive

    SECTION("also when training has pushed a class's support below zero") {
        // s = -0.1 - (-0.3) = 0.2 > 0 although the support toward positive is negative: C_1 does
        // not hold, and the default answer in that case is still the class the sign points to.
        const auto decision = apply(support(-0.3, -0.1), rule);
        CHECK(decision.label == Label::positive);
        CHECK(decision.basis == Basis::constraint_not_met);
    }
}

TEST_CASE("eta sets the least support a class needs", "[decision]") {
    DecisionRule rule;
    rule.eta[pos] = 0.4;
    rule.otherwise[pos] = Label::negative; // not enough evidence for positive: answer negative

    CHECK(apply(support(0.1, 0.5), rule) == positive_met);
    const auto weak = apply(support(0.1, 0.3), rule);
    CHECK(weak.label == Label::negative);
    CHECK(weak.basis == Basis::constraint_not_met);
    // The bound is strict.
    CHECK(apply(support(0.1, 0.4), rule).basis == Basis::constraint_not_met);
    // The negative side is untouched.
    CHECK(apply(support(0.5, 0.1), rule) == negative_met);
}

TEST_CASE("eta-bar sets the share of the total support a class needs", "[decision]") {
    DecisionRule rule;
    rule.eta_bar[pos] = 0.75; // s(1) > 3 s(-1)
    rule.otherwise[pos] = Label::negative;

    CHECK(apply(support(0.1, 0.4), rule) == positive_met);           // 0.4 > 0.3
    CHECK(apply(support(0.1, 0.25), rule).label == Label::negative); // 0.25 < 0.3
    CHECK(apply(support(0.1, 0.25), rule).basis == Basis::constraint_not_met);

    SECTION("at 1 the constraint cannot hold") {
        rule.eta_bar[pos] = 1.0;
        CHECK(apply(support(0.0, 0.9), rule).basis == Basis::constraint_not_met);
        CHECK(apply(support(0.1, 0.9), rule).label == Label::negative);
    }
}

TEST_CASE("each class has its own constraint and its own answer when it fails", "[decision]") {
    DecisionRule rule;
    rule.eta[neg] = 0.5;
    rule.otherwise[neg] = Label::positive; // not enough evidence for negative: answer positive

    const auto weak = apply(support(0.3, 0.1), rule);
    CHECK(weak.label == Label::positive);
    CHECK(weak.basis == Basis::constraint_not_met);
    CHECK(apply(support(0.6, 0.1), rule) == negative_met);
    CHECK(apply(support(0.1, 0.3), rule) == positive_met);
}

TEST_CASE("a case that shares nothing with the training set gets a prevalence draw", "[decision]") {
    const DecisionRule rule;
    const Support unknown = support(0.0, 0.0, 6, 6);

    const auto below = hcbr::decide(unknown, rule, 0.3, 0.29);
    CHECK(below.label == Label::positive);
    CHECK(below.basis == Basis::prevalence_draw);
    CHECK(hcbr::decide(unknown, rule, 0.3, 0.3).label == Label::negative);
    CHECK(hcbr::decide(unknown, rule, 0.0, 0.0).label == Label::negative); // no positive case
    CHECK(hcbr::decide(unknown, rule, 1.0, 0.999).label == Label::positive);

    SECTION("a case without any feature too") {
        CHECK(hcbr::decide(support(0.0, 0.0, 0, 0), rule, 0.3, 0.1).basis ==
              Basis::prevalence_draw);
    }
    SECTION("one known feature is enough to consult the model") {
        CHECK(hcbr::decide(support(0.0, 0.1, 6, 5), rule, 0.0, 0.9) == positive_met);
    }
}

TEST_CASE("the number of known features the model needs can be raised", "[decision]") {
    DecisionRule rule;
    rule.min_known = 4;
    CHECK(apply(support(0.1, 0.5, 10, 6), rule).basis == Basis::constraint_met);  // 4 known
    CHECK(apply(support(0.1, 0.5, 10, 7), rule).basis == Basis::prevalence_draw); // 3 known

    SECTION("and set to 0, which consults the model on every case") {
        rule.min_known = 0;
        const auto decision = apply(support(0.0, 0.0, 6, 6), rule);
        CHECK(decision.label == Label::negative);
        CHECK(decision.basis == Basis::constraint_not_met);
        CHECK(apply(support(0.0, 0.0, 0, 0), rule).basis == Basis::constraint_not_met);
    }
}

TEST_CASE("the share of unknown features can be capped", "[decision]") {
    DecisionRule rule;
    rule.max_discretionary_share = 0.5;
    CHECK(apply(support(0.1, 0.5, 10, 5), rule).basis == Basis::constraint_met); // exactly half
    CHECK(apply(support(0.1, 0.5, 10, 6), rule).basis == Basis::prevalence_draw);
}

TEST_CASE("hyper-parameters outside their range are refused", "[decision]") {
    const auto invalid = [](const DecisionRule& rule) {
        const auto result = hcbr::validate(rule);
        return !result.has_value() && result.error().code == Errc::invalid_argument;
    };
    CHECK(hcbr::validate(DecisionRule{}).has_value());

    DecisionRule rule;
    rule.eta[pos] = -0.1;
    CHECK(invalid(rule));

    rule = {};
    rule.eta_bar[neg] = 1.5;
    CHECK(invalid(rule));

    rule = {};
    rule.eta_bar[pos] = std::numeric_limits<double>::quiet_NaN();
    CHECK(invalid(rule));

    rule = {};
    rule.max_discretionary_share = -0.01;
    CHECK(invalid(rule));

    rule = {};
    rule.eta[neg] = std::nan("");
    CHECK(invalid(rule));
}
