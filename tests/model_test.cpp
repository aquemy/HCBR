#include <hcbr/decision.hpp>
#include <hcbr/error.hpp>
#include <hcbr/model.hpp>
#include <hcbr/projection.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/trainer.hpp>
#include <hcbr/types.hpp>

#include "reference.hpp"
#include "support.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

using Catch::Approx;
using hcbr::Basis;
using hcbr::Errc;
using hcbr::FeatureId;
using hcbr::FitOptions;
using hcbr::Label;
using hcbr::Model;
using hcbr::Projector;
using hcbr::SupportPolicy;
using hcbr::VisitOrder;
using hcbr::test::case_set;
using hcbr::test::ids;
using hcbr::test::paper_example;
namespace reference = hcbr::test::reference;

namespace {

Model fit(const reference::Sample& sample, const FitOptions& options = {}) {
    auto model = Model::fit(case_set(sample.cases, sample.labels), options);
    REQUIRE(model.has_value());
    return std::move(*model);
}

std::vector<FeatureId> features(const std::vector<std::uint32_t>& values) {
    std::vector<FeatureId> out;
    out.reserve(values.size());
    for (const auto value : values) {
        out.emplace_back(value);
    }
    return out;
}

} // namespace

TEST_CASE("the paper's example gives the supports the paper prints", "[model][paper]") {
    const auto example = paper_example();
    const Model model = fit(example);
    Projector projector;

    // Exact values from rational arithmetic; the paper prints 0.0086, -0.0946 and 0.0751.
    const std::vector<double> exact{425.0 / 49203, -7091.0 / 74976, 1231.0 / 16401};
    const std::vector<double> printed{0.0086, -0.0946, 0.0751};
    for (std::size_t c = 0; c < example.cases.size(); ++c) {
        CAPTURE(c);
        const auto support = model.support(features(example.cases[c]), projector);
        CHECK(support.net == Approx(exact[c]).epsilon(1e-13));
        CHECK(support.net == Approx(printed[c]).margin(5e-5));
        CHECK(support.net ==
              Approx(support.toward[1] - support.toward[0]).margin(1e-16).epsilon(1e-13));
        CHECK(support.discretionary == 0U);

        const auto prediction = model.predict(features(example.cases[c]), {}, projector);
        CHECK(prediction.label == example.labels[c]);
        CHECK(prediction.basis == Basis::constraint_met);
    }
    CHECK(model.prevalence() == Approx(2.0 / 3));
    CHECK(model.mistakes_per_epoch().size() == 1U);
    CHECK(model.mistakes_per_epoch().front() == 0U);

    SECTION("and the support of the new case the paper discusses") {
        // A case that takes e1, e2, e3 entirely and one feature each of e5, e6 and e7:
        //   s = 1/8 (2 mu1 + mu2 + 2 mu3 + mu5 + mu6 + mu7), which the paper gives as -0.0103.
        const auto support = model.support(ids({0, 1, 2, 3, 4, 8, 9, 11}), projector);
        CHECK(support.size == 8U);
        CHECK(support.net == Approx(-0.010301074121496657).epsilon(1e-12));
        CHECK(support.net == Approx(-0.0103).margin(5e-5));
        CHECK(model.predict(ids({0, 1, 2, 3, 4, 8, 9, 11}), {}, projector).label ==
              Label::negative);
    }
}

TEST_CASE("the same example under the same-class policy", "[model][paper]") {
    const auto example = paper_example();
    const Model model = fit(example, {.support = SupportPolicy::same_class});
    Projector projector;
    const std::vector<double> exact{82.0 / 1197, -467.0 / 2736, 45.0 / 266};
    for (std::size_t c = 0; c < example.cases.size(); ++c) {
        CAPTURE(c);
        CHECK(model.support(features(example.cases[c]), projector).net ==
              Approx(exact[c]).epsilon(1e-13));
    }
}

TEST_CASE("a model cannot be fitted on no case", "[model]") {
    const auto model = Model::fit(hcbr::CaseSet{});
    REQUIRE_FALSE(model.has_value());
    CHECK(model.error().code == Errc::invalid_argument);
}

TEST_CASE("unknown features dilute the support of a case", "[model]") {
    const auto example = paper_example();
    const Model model = fit(example);
    Projector projector;

    const auto plain = model.support(features(example.cases[2]), projector);
    auto with_unknown = features(example.cases[2]);
    for (std::uint32_t f = 100; f < 107; ++f) { // as many unknown features as known ones
        with_unknown.emplace_back(f);
    }
    const auto diluted = model.support(with_unknown, projector);

    CHECK(diluted.size == 14U);
    CHECK(diluted.discretionary == 7U);
    CHECK(diluted.known() == 7U);
    CHECK(diluted.net == Approx(plain.net / 2).epsilon(1e-13)); // w = |x n e| / |x|
}

TEST_CASE("a case the training set knows nothing about is decided by a draw", "[model]") {
    // One positive case out of four: the prevalence is 1/4.
    const reference::Sample sample{
        .cases = {{0, 1}, {1, 2}, {2, 3}, {3, 4}},
        .labels = {Label::positive, Label::negative, Label::negative, Label::negative}};
    const Model model = fit(sample, {.seed = 2018});
    Projector projector;
    REQUIRE(model.prevalence() == 0.25);

    SECTION("the same case always gets the same answer") {
        const auto first = model.predict(ids({50, 51}), {}, projector);
        CHECK(first.basis == Basis::prevalence_draw);
        for (int i = 0; i < 5; ++i) {
            static_cast<void>(model.predict(ids({60, 61, 62}), {}, projector));
            CHECK(model.predict(ids({50, 51}), {}, projector).label == first.label);
        }
    }
    SECTION("over many cases, the positive answers follow the prevalence") {
        // 20,000 draws at p = 1/4: 5,000 expected, standard deviation about 61.
        int positive = 0;
        for (std::uint32_t f = 1000; f < 21'000; ++f) {
            if (model.predict(ids({f}), {}, projector).label == Label::positive) {
                ++positive;
            }
        }
        CHECK(std::abs(positive - 5000) < 400);
    }
    SECTION("another seed draws differently") {
        const Model other = fit(sample, {.seed = 2019});
        int differing = 0;
        for (std::uint32_t f = 1000; f < 1200; ++f) {
            if (model.predict(ids({f}), {}, projector).label !=
                other.predict(ids({f}), {}, projector).label) {
                ++differing;
            }
        }
        CHECK(differing > 0);
    }
}

TEST_CASE("prediction on a training case is the decision training made", "[model]") {
    // After a pass without a mistake, every training case must be predicted with its own label:
    // prediction and training compute the same support, to the last bit.
    std::mt19937_64 rng{0x589965CC75374CC3ULL};
    Projector projector;
    std::size_t converged = 0;
    for (int trial = 0; trial < 400; ++trial) {
        const auto sample = reference::random_sample(rng, 14);
        const Model model = fit(sample, {.training = {.epochs = 200}});
        CAPTURE(trial, sample.cases);
        if (model.mistakes_per_epoch().back() != 0) {
            continue; // not separable by this model; nothing to check
        }
        ++converged;
        for (std::size_t c = 0; c < sample.cases.size(); ++c) {
            if (sample.cases[c].empty()) {
                continue; // no feature: decided by a draw, not by the model
            }
            REQUIRE(model.predict(features(sample.cases[c]), {}, projector).label ==
                    sample.labels[c]);
        }
    }
    CHECK(converged > 50);
}

TEST_CASE("fitting twice gives the same model", "[model]") {
    std::mt19937_64 rng{0x1D8E4E27C47D124FULL};
    const auto sample = reference::random_sample(rng, 40);
    const FitOptions options{.support = SupportPolicy::same_class,
                             .training = {.epochs = 5, .order = VisitOrder::shuffled},
                             .seed = 7};
    const Model a = fit(sample, options);
    const Model b = fit(sample, options);
    CHECK(a.partition() == b.partition());
    for (const auto label : {Label::negative, Label::positive}) {
        CHECK(std::vector<double>(a.mu(label).begin(), a.mu(label).end()) ==
              std::vector<double>(b.mu(label).begin(), b.mu(label).end()));
    }
    CHECK(a.options().seed == 7U);
    CHECK(a.labels().size() == sample.cases.size());
}
