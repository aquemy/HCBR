#include <hcbr/partition.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/trainer.hpp>
#include <hcbr/types.hpp>

#include "reference.hpp"
#include "support.hpp"
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <random>
#include <utility>
#include <vector>

using hcbr::Label;
using hcbr::Partition;
using hcbr::PerClass;
using hcbr::SupportPolicy;
using hcbr::TrainOptions;
using hcbr::VisitOrder;
using hcbr::test::case_set;
using hcbr::test::paper_example;
namespace reference = hcbr::test::reference;

namespace {

constexpr std::size_t neg = hcbr::index(Label::negative);
constexpr std::size_t pos = hcbr::index(Label::positive);

struct Fitted {
    Partition partition;
    PerClass mu;
};

Fitted before_training(const reference::Sample& sample,
                       SupportPolicy policy = SupportPolicy::all_cases) {
    auto partition = Partition::build(case_set(sample.cases, sample.labels));
    REQUIRE(partition.has_value());
    PerClass mu = hcbr::normalized(hcbr::intrinsic_strength(*partition, sample.labels, policy));
    return {.partition = std::move(*partition), .mu = std::move(mu)};
}

} // namespace

TEST_CASE("training leaves the strengths alone when every case is classified right", "[trainer]") {
    // The paper's example: all three cases are right from the start.
    const auto example = paper_example();
    auto fitted = before_training(example);
    const PerClass before = fitted.mu;

    const auto mistakes =
        hcbr::train(fitted.partition, example.labels, fitted.mu, {.epochs = 10}, 0);

    CHECK(mistakes == std::vector<std::size_t>{0}); // one clean pass, then it stops
    CHECK(fitted.mu == before);
}

TEST_CASE("a misclassified case moves each of its elements toward its class", "[trainer]") {
    // x1 = {0} is negative, x2 = {0, 1} is positive. Elements: e0 = {0}, e1 = {1}.
    //   mu(1) = (3/4, 1/4), mu(-1) = (1, 0), so mu = (-1/4, 1/4).
    //   s(x1) = -1/4: negative, right.
    //   s(x2) = 1/2 (-1/4) + 1/2 (1/4) = 0: not positive, wrong.
    // The correction for x2 is w |mu| = 1/2 * 1/4 = 1/8 on each element.
    const reference::Sample sample{.cases = {{0}, {0, 1}},
                                   .labels = {Label::negative, Label::positive}};
    auto fitted = before_training(sample);
    REQUIRE(fitted.mu[pos] == std::vector<double>{0.75, 0.25});
    REQUIRE(fitted.mu[neg] == std::vector<double>{1.0, 0.0});

    SECTION("after one epoch") {
        const auto mistakes =
            hcbr::train(fitted.partition, sample.labels, fitted.mu, {.epochs = 1}, 0);
        CHECK(mistakes == std::vector<std::size_t>{1});
        CHECK(fitted.mu[pos] == std::vector<double>{0.875, 0.375});
        CHECK(fitted.mu[neg] == std::vector<double>{0.875, -0.125});
    }
    SECTION("the second epoch finds nothing to correct, and training stops there") {
        // Now mu = (0, 1/2): s(x1) = 0, negative, right; s(x2) = 1/4, positive, right.
        const auto mistakes =
            hcbr::train(fitted.partition, sample.labels, fitted.mu, {.epochs = 50}, 0);
        CHECK(mistakes == std::vector<std::size_t>{1, 0});
        CHECK(fitted.mu[pos] == std::vector<double>{0.875, 0.375});
        CHECK(fitted.mu[neg] == std::vector<double>{0.875, -0.125});
    }
}

TEST_CASE("zero epochs is no training", "[trainer]") {
    const reference::Sample sample{.cases = {{0}, {0, 1}},
                                   .labels = {Label::negative, Label::positive}};
    auto fitted = before_training(sample);
    const PerClass before = fitted.mu;
    CHECK(hcbr::train(fitted.partition, sample.labels, fitted.mu, {.epochs = 0}, 0).empty());
    CHECK(fitted.mu == before);
}

TEST_CASE("training follows the algorithm of the paper, on random cases", "[trainer]") {
    // Both trainers start from the same strengths, so that this test is about the training
    // algorithm alone and can be exact; the strengths are compared with the definitions in their
    // own test. Starting each trainer from its own strengths would not work: on small symmetric
    // samples a support is often 0 in exact arithmetic, two correct computations of the strengths
    // then land on either side of 0, and the case is classified differently. That happened on 63
    // of 5,000 random samples when measured.
    std::mt19937_64 rng{0xE7037ED1A0B428DBULL};
    std::size_t with_mistakes = 0;
    for (int trial = 0; trial < 800; ++trial) {
        const auto sample = reference::random_sample(rng, 12);
        const auto policy = trial % 2 == 0 ? SupportPolicy::all_cases : SupportPolicy::same_class;
        const std::size_t epochs = 1 + (static_cast<std::size_t>(trial) % 4);
        CAPTURE(trial, sample.cases, epochs);

        auto fitted = before_training(sample, policy);
        PerClass expected = fitted.mu;

        const auto mistakes =
            hcbr::train(fitted.partition, sample.labels, fitted.mu, {.epochs = epochs}, 0);
        const auto expected_mistakes =
            reference::train(sample.cases, sample.labels, expected, epochs);

        REQUIRE(mistakes == expected_mistakes);
        REQUIRE(fitted.mu == expected); // bit for bit
        if (mistakes.front() > 0) {
            ++with_mistakes;
        }
    }
    // Most samples must need correcting, or the comparison above would be about nothing.
    CHECK(with_mistakes > 400);
}

TEST_CASE("a shuffled visit order depends on the seed and on nothing else", "[trainer]") {
    // Random cases large enough for the order to matter.
    std::mt19937_64 rng{0x8EBC6AF09C88C6E3ULL};
    reference::Sample sample;
    std::size_t differing = 0;
    for (int trial = 0; trial < 40; ++trial) {
        sample = reference::random_sample(rng, 30);
        const TrainOptions shuffled{.epochs = 3, .order = VisitOrder::shuffled};

        auto first = before_training(sample);
        auto second = before_training(sample);
        auto other_seed = before_training(sample);
        const auto a = hcbr::train(first.partition, sample.labels, first.mu, shuffled, 11);
        const auto b = hcbr::train(second.partition, sample.labels, second.mu, shuffled, 11);
        hcbr::train(other_seed.partition, sample.labels, other_seed.mu, shuffled, 12);

        REQUIRE(a == b);
        REQUIRE(first.mu == second.mu); // bit for bit
        if (first.mu != other_seed.mu) {
            ++differing;
        }
    }
    // The order must matter at least sometimes, or the option would do nothing.
    CHECK(differing > 0);
}
