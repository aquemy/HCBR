#include <hcbr/csr.hpp>
#include <hcbr/dataset.hpp>
#include <hcbr/decision.hpp>
#include <hcbr/error.hpp>
#include <hcbr/model.hpp>
#include <hcbr/partition.hpp>
#include <hcbr/projection.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/trainer.hpp>
#include <hcbr/types.hpp>

#include "reference.hpp"
#include "support.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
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

TEST_CASE("the paper's example, explained", "[model][explain][paper]") {
    const Model model = fit(paper_example());
    Projector projector;

    // x2 = e3 + e5 + e6 + e7, of sizes 2, 1, 2 and 3: eight features.
    const auto explanation = model.explain(ids({3, 4, 8, 9, 10, 11, 12, 13}), {}, projector);
    CHECK(explanation.prediction.label == Label::negative);
    REQUIRE(explanation.contributions.size() == 4U);

    // The largest first: e7, which only the negative case contains, then e6, e5 and e3.
    const std::vector<std::uint32_t> order{6, 5, 4, 2};
    const std::vector<std::uint32_t> shared{3, 2, 1, 2};
    const std::vector<double> value{(3.0 / 8) * (-27.0 / 142), (2.0 / 8) * (-575.0 / 7029),
                                    (1.0 / 8) * (-971.0 / 28116), (2.0 / 8) * (14.0 / 2343)};
    const std::vector<std::size_t> in_positive{0, 1, 1, 2};
    for (std::size_t i = 0; i < 4; ++i) {
        CAPTURE(i);
        const auto& contribution = explanation.contributions[i];
        CHECK(contribution.element.value() == order[i]);
        CHECK(contribution.shared == shared[i]);
        CHECK(contribution.weight == static_cast<double>(shared[i]) / 8.0);
        CHECK(contribution.value == Approx(value[i]).epsilon(1e-12));
        CHECK(contribution.cases[index(Label::positive)] == in_positive[i]);
        CHECK(contribution.cases[index(Label::negative)] == 1U);
    }
}

TEST_CASE("an explanation accounts for the whole support", "[model][explain]") {
    std::mt19937_64 rng{0xD6E8FEB86659FD93ULL};
    Projector projector;
    for (int trial = 0; trial < 400; ++trial) {
        const auto sample = reference::random_sample(rng, 12);
        const Model model = fit(sample, {.training = {.epochs = 2}, .seed = rng()});
        // A case over a universe a little larger than the training one: known and unknown ids.
        std::vector<std::uint32_t> raw;
        for (std::uint32_t f = 0; f < 26; ++f) {
            if (rng() % 3 == 0) {
                raw.push_back(f);
            }
        }
        const auto x = features(raw);
        CAPTURE(trial, sample.cases, raw);

        const auto explanation = model.explain(x, {}, projector);
        const auto prediction = model.predict(x, {}, projector);
        REQUIRE(explanation.prediction.label == prediction.label);
        REQUIRE(explanation.prediction.basis == prediction.basis);
        REQUIRE(explanation.prediction.support.net == prediction.support.net);

        double net = 0.0;
        std::array<double, 2> toward{};
        std::size_t known = 0;
        double previous = HUGE_VAL;
        for (const auto& contribution : explanation.contributions) {
            net += contribution.value;
            known += contribution.shared;
            for (std::size_t l = 0; l < 2; ++l) {
                toward[l] += contribution.weight * contribution.mu[l];
            }
            REQUIRE(std::abs(contribution.value) <= previous);
            previous = std::abs(contribution.value);

            // The class counts, from the definition: training cases that contain the element.
            const auto members = model.partition().features(contribution.element);
            std::array<std::size_t, 2> counted{};
            for (std::size_t c = 0; c < sample.cases.size(); ++c) {
                const auto& features_of_case = sample.cases[c];
                if (std::ranges::find(features_of_case, members.front().value()) !=
                    features_of_case.end()) {
                    ++counted[index(sample.labels[c])];
                }
            }
            REQUIRE(contribution.cases == counted);
        }
        REQUIRE(known + prediction.support.discretionary == x.size());
        REQUIRE(net == Approx(prediction.support.net).margin(1e-14).epsilon(1e-12));
        for (std::size_t l = 0; l < 2; ++l) {
            REQUIRE(toward[l] == Approx(prediction.support.toward[l]).margin(1e-14).epsilon(1e-12));
        }
    }
}

TEST_CASE("the nearest cases are the training cases that share the most", "[model][explain]") {
    const Model model = fit(paper_example());
    Projector projector;
    const auto x2 = ids({3, 4, 8, 9, 10, 11, 12, 13});

    // x2 itself, then x1 (shares e3 and e6: 4 of 8) and x3 (shares e3 and e5: 3 of 8).
    const auto nearest = model.nearest_cases(x2, 5, projector);
    REQUIRE(nearest.size() == 3U);
    CHECK(nearest[0] ==
          hcbr::Neighbour{.id = hcbr::CaseId{1}, .label = Label::negative, .shared = 1.0});
    CHECK(nearest[1] ==
          hcbr::Neighbour{.id = hcbr::CaseId{0}, .label = Label::positive, .shared = 0.5});
    CHECK(nearest[2] ==
          hcbr::Neighbour{.id = hcbr::CaseId{2}, .label = Label::positive, .shared = 0.375});

    SECTION("no more than asked for") {
        const auto two = model.nearest_cases(x2, 2, projector);
        REQUIRE(two.size() == 2U);
        CHECK(two[0].id == hcbr::CaseId{1});
        CHECK(two[1].id == hcbr::CaseId{0});
        CHECK(model.nearest_cases(x2, 0, projector).empty());
    }
    SECTION("a case that shares nothing has no neighbour") {
        CHECK(model.nearest_cases(ids({100, 200}), 5, projector).empty());
        CHECK(model.nearest_cases({}, 5, projector).empty());
    }
    SECTION("unknown features lower every share") {
        // Half of the case is unknown to the model.
        const auto diluted = model.nearest_cases(
            ids({3, 4, 8, 9, 10, 11, 12, 13, 100, 101, 102, 103, 104, 105, 106, 107}), 1,
            projector);
        REQUIRE(diluted.size() == 1U);
        CHECK(diluted[0].id == hcbr::CaseId{1});
        CHECK(diluted[0].shared == 0.5);
    }
    SECTION("equal shares are ordered by case number") {
        const Model twins =
            fit({.cases = {{5, 6}, {1, 2}, {1, 2}, {1, 2, 3}},
                 .labels = {Label::negative, Label::positive, Label::negative, Label::positive}});
        const auto found = twins.nearest_cases(ids({1, 2}), 4, projector);
        REQUIRE(found.size() == 3U);
        CHECK(found[0].id == hcbr::CaseId{1});
        CHECK(found[1].id == hcbr::CaseId{2});
        CHECK(found[2].id == hcbr::CaseId{3});
        CHECK(found[0].shared == 1.0);
        CHECK(found[2].shared == 1.0);
    }
}

TEST_CASE("the nearest cases are those a search through every training case finds",
          "[model][explain]") {
    std::mt19937_64 rng{2024};
    // The same projector throughout: a query must leave its scratch memory as it found it.
    Projector projector;
    for (int trial = 0; trial < 300; ++trial) {
        // Dense samples make a query read lists longer than the training set; sparse ones, with
        // two features out of many per case, make it read a few short lists.
        reference::Sample sample;
        if (trial % 2 == 0) {
            sample = reference::random_sample(rng, 40);
        } else {
            const std::size_t count = 1 + (rng() % 60);
            for (std::size_t i = 0; i < count; ++i) {
                const auto low = static_cast<std::uint32_t>(rng() % 150);
                const auto high = static_cast<std::uint32_t>(150 + (rng() % 150));
                sample.cases.push_back({low, high});
                sample.labels.push_back(rng() % 2 == 0 ? Label::positive : Label::negative);
            }
        }
        const Model model = fit(sample);
        const hcbr::Partition& partition = model.partition();

        for (int query = 0; query < 4; ++query) {
            const auto& raw = sample.cases[rng() % sample.cases.size()];
            std::vector<FeatureId> x = features(raw);
            if (query % 2 == 1 && !x.empty()) {
                x.pop_back(); // not a training case any more
            }

            // What each training case shares with x, by the definition.
            Projector other;
            const hcbr::Projection projection = other.project(partition, x);
            std::vector<hcbr::Neighbour> expected;
            for (std::size_t c = 0; c < sample.cases.size(); ++c) {
                const auto elements =
                    partition.elements(hcbr::CaseId{static_cast<std::uint32_t>(c)});
                double shared = 0.0;
                bool any = false;
                for (const hcbr::Overlap& overlap : projection.overlaps) {
                    if (std::ranges::find(elements, overlap.element) != elements.end()) {
                        shared += static_cast<double>(overlap.count) /
                                  static_cast<double>(projection.size);
                        any = true;
                    }
                }
                if (any) {
                    expected.push_back({.id = hcbr::CaseId{static_cast<std::uint32_t>(c)},
                                        .label = sample.labels[c],
                                        .shared = shared});
                }
            }
            std::ranges::sort(expected, [](const hcbr::Neighbour& a, const hcbr::Neighbour& b) {
                return a.shared != b.shared ? a.shared > b.shared : a.id < b.id;
            });

            for (const std::size_t count :
                 {std::size_t{0}, std::size_t{1}, std::size_t{3}, sample.cases.size() + 5}) {
                CAPTURE(trial, query, count);
                std::vector<hcbr::Neighbour> wanted = expected;
                wanted.resize(std::min(count, wanted.size()));
                CHECK(model.nearest_cases(x, count, projector) == wanted);
            }
        }
    }
}

TEST_CASE("a batch is classified as its rows are, on any number of threads", "[model][parallel]") {
    std::mt19937_64 rng{77};
    // Enough rows for several blocks, some with features the model has never seen, so that
    // the draws of the decision rule are covered too.
    reference::Sample sample;
    for (std::size_t i = 0; i < (3 * Model::batch_block) + 17; ++i) {
        std::vector<std::uint32_t> row;
        for (std::uint32_t f = 0; f < 40; ++f) {
            if (rng() % 4 == 0) {
                row.push_back(f);
            }
        }
        sample.cases.push_back(std::move(row));
        sample.labels.push_back(rng() % 2 == 0 ? Label::positive : Label::negative);
    }
    const hcbr::CaseSet training = case_set(sample.cases, sample.labels);
    const Model model = Model::fit(training, {.seed = 5}).value();

    hcbr::Csr<FeatureId> queries;
    for (std::size_t i = 0; i < (2 * Model::batch_block) + 300; ++i) {
        std::vector<FeatureId> row;
        // One row in five is made of features no training case has.
        const std::uint32_t first = i % 5 == 0 ? 1000U : 0U;
        const std::uint32_t last = i % 5 == 0 ? 1010U : 60U;
        for (std::uint32_t f = first; f < last; ++f) {
            if (rng() % 3 == 0) {
                row.emplace_back(f);
            }
        }
        queries.push_row(row);
    }
    hcbr::DecisionRule rule;
    rule.max_discretionary_share = 0.4;

    Projector projector;
    std::vector<hcbr::Prediction> expected;
    std::size_t drawn = 0;
    for (std::size_t i = 0; i < queries.rows(); ++i) {
        expected.push_back(model.predict(queries.row(i), rule, projector));
        drawn += expected.back().basis == Basis::prevalence_draw ? 1U : 0U;
    }
    REQUIRE(drawn > 100U);
    REQUIRE(drawn < queries.rows());

    const auto same = [](const hcbr::Prediction& a, const hcbr::Prediction& b) {
        return a.label == b.label && a.basis == b.basis && a.support.net == b.support.net &&
               a.support.toward == b.support.toward && a.support.size == b.support.size &&
               a.support.discretionary == b.support.discretionary;
    };
    for (const std::size_t threads :
         {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{8}, std::size_t{0}}) {
        CAPTURE(threads);
        const auto batch = model.predict_batch(queries, rule, threads);
        REQUIRE(batch.size() == expected.size());
        CHECK(std::ranges::equal(batch, expected, same));
    }
    CHECK(model.predict_batch(hcbr::Csr<FeatureId>{}, rule, 4).empty());

    SECTION("and the model itself does not depend on the threads it was fitted with") {
        for (const std::size_t threads : {std::size_t{2}, std::size_t{8}, std::size_t{0}}) {
            CAPTURE(threads);
            const Model again = Model::fit(training, {.seed = 5}, threads).value();
            CHECK(again.partition() == model.partition());
            CHECK(std::ranges::equal(again.mu(Label::negative), model.mu(Label::negative)));
            CHECK(std::ranges::equal(again.mu(Label::positive), model.mu(Label::positive)));
            CHECK(std::ranges::equal(again.mistakes_per_epoch(), model.mistakes_per_epoch()));
        }
    }
}

TEST_CASE("a model is reassembled from its parts, or refused", "[model]") {
    const Model model = fit(paper_example(), {.seed = 3});
    const auto parts = [&model] {
        return hcbr::PerClass{
            std::vector<double>(model.mu(Label::negative).begin(), model.mu(Label::negative).end()),
            std::vector<double>(model.mu(Label::positive).begin(),
                                model.mu(Label::positive).end())};
    };
    const std::vector<Label> labels(model.labels().begin(), model.labels().end());
    const auto refused = [](const hcbr::Result<Model>& result) {
        return !result.has_value() && result.error().code == Errc::invalid_model;
    };

    const auto same = Model::from_parts(model.partition(), parts(), labels, model.options(), {0});
    REQUIRE(same.has_value());
    CHECK(same->partition() == model.partition());
    CHECK(same->prevalence() == model.prevalence());
    Projector projector;
    CHECK(same->support(ids({0, 3, 9}), projector).net ==
          model.support(ids({0, 3, 9}), projector).net);

    SECTION("one label too few") {
        CHECK(refused(Model::from_parts(model.partition(), parts(),
                                        {Label::positive, Label::negative}, {}, {})));
    }
    SECTION("no case at all") {
        CHECK(refused(Model::from_parts(hcbr::Partition{}, {}, {}, {}, {})));
    }
    SECTION("a strength missing") {
        auto mu = parts();
        mu[0].pop_back();
        CHECK(refused(Model::from_parts(model.partition(), mu, labels, {}, {})));
    }
    SECTION("a strength that is not finite") {
        auto mu = parts();
        mu[1][2] = std::nan("");
        CHECK(refused(Model::from_parts(model.partition(), mu, labels, {}, {})));
        mu = parts();
        mu[0][0] = HUGE_VAL;
        CHECK(refused(Model::from_parts(model.partition(), mu, labels, {}, {})));
    }
}
