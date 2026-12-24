#include <hcbr/partition.hpp>
#include <hcbr/strength.hpp>
#include <hcbr/types.hpp>

#include "reference.hpp"
#include "support.hpp"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

using Catch::Approx;
using hcbr::Label;
using hcbr::Partition;
using hcbr::PerClass;
using hcbr::SupportPolicy;
using hcbr::test::case_set;
using hcbr::test::paper_example;
namespace reference = hcbr::test::reference;

namespace {

constexpr std::size_t neg = hcbr::index(Label::negative);
constexpr std::size_t pos = hcbr::index(Label::positive);

Partition partition_of(const reference::Sample& sample) {
    auto partition = Partition::build(case_set(sample.cases, sample.labels));
    REQUIRE(partition.has_value());
    return std::move(*partition);
}

void check_equal(const std::vector<double>& actual, const std::vector<double>& expected) {
    REQUIRE(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        CAPTURE(i);
        CHECK(actual[i] == Approx(expected[i]).margin(1e-15).epsilon(1e-13));
    }
}

/// mu(e) = mu(1)(e) - mu(-1)(e) for every element.
std::vector<double> net_of(const PerClass& mu) {
    std::vector<double> net;
    net.reserve(mu[pos].size());
    for (std::size_t e = 0; e < mu[pos].size(); ++e) {
        net.push_back(mu[pos][e] - mu[neg][e]);
    }
    return net;
}

double total(const std::vector<double>& values) {
    return std::accumulate(values.begin(), values.end(), 0.0);
}

} // namespace

TEST_CASE("the paper's example, summing over every case that contains the element",
          "[strength][paper]") {
    const auto example = paper_example();
    const auto partition = partition_of(example);
    const PerClass strength =
        hcbr::intrinsic_strength(partition, example.labels, SupportPolicy::all_cases);

    // The exact values, recomputed from the definitions in rational arithmetic. To four decimals
    // they are the vectors the paper prints,
    //   S(1)  = (0.0286, 0.0286, 0.1959, 0.0643, 0.0173, 0.0694, 0.0000)
    //   S(-1) = (0.0000, 0.0000, 0.2024, 0.0000, 0.0327, 0.1071, 0.0804)
    // except the last entry of S(-1), printed 0.0000: e7 belongs to the negative case x2 only, and
    // the strengths printed after it are those obtained with 0.0804.
    check_equal(strength[pos],
                {1.0 / 35, 1.0 / 35, 48.0 / 245, 9.0 / 140, 17.0 / 980, 17.0 / 245, 0.0});
    check_equal(strength[neg], {0.0, 0.0, 17.0 / 84, 0.0, 11.0 / 336, 3.0 / 28, 9.0 / 112});

    SECTION("the step the paper works out: S(1)(e3) = 2/14 (4/10 + 4/7 + 4/10)") {
        CHECK(strength[pos][2] ==
              Approx((2.0 / 14) * ((4.0 / 10) + (4.0 / 7) + (4.0 / 10))).epsilon(1e-14));
        CHECK(strength[pos][2] == Approx(0.1959).margin(5e-5));
    }

    SECTION("after normalisation, mu is the vector the paper prints") {
        const std::vector<double> net = net_of(hcbr::normalized(strength));
        check_equal(net, {7.0 / 99, 7.0 / 99, 14.0 / 2343, 7.0 / 44, -971.0 / 28116, -575.0 / 7029,
                          -27.0 / 142});
        const std::vector<double> printed{0.0707,  0.0707,  0.0060, 0.1591,
                                          -0.0345, -0.0818, -0.1901};
        for (std::size_t e = 0; e < net.size(); ++e) {
            CAPTURE(e);
            CHECK(net[e] == Approx(printed[e]).margin(5e-5));
        }
    }
}

TEST_CASE("the paper's example, summing over the cases of the same class only",
          "[strength][paper]") {
    const auto example = paper_example();
    const auto partition = partition_of(example);
    const PerClass strength =
        hcbr::intrinsic_strength(partition, example.labels, SupportPolicy::same_class);

    // Recomputed from the definition in rational arithmetic. S(1)(e3) loses the term of x2, which
    // is a negative case: 2/14 (4/10 + 4/10) = 4/35.
    check_equal(strength[pos], {1.0 / 35, 1.0 / 35, 4.0 / 35, 9.0 / 140, 1.0 / 140, 1.0 / 35, 0.0});
    check_equal(strength[neg], {0.0, 0.0, 1.0 / 28, 0.0, 1.0 / 112, 1.0 / 28, 9.0 / 112});

    check_equal(net_of(hcbr::normalized(strength)),
                {2.0 / 19, 2.0 / 19, 34.0 / 171, 9.0 / 38, -5.0 / 171, -20.0 / 171, -0.5});
}

TEST_CASE("the strengths are those of the definitions, on random cases", "[strength]") {
    std::mt19937_64 rng{0x2545F4914F6CDD1DULL};
    for (int trial = 0; trial < 1500; ++trial) {
        const auto sample = reference::random_sample(rng);
        const auto partition = partition_of(sample);
        for (const auto policy : {SupportPolicy::all_cases, SupportPolicy::same_class}) {
            CAPTURE(trial, sample.cases, policy == SupportPolicy::all_cases);
            const PerClass actual = hcbr::intrinsic_strength(partition, sample.labels, policy);
            const PerClass expected =
                reference::intrinsic_strength(sample.cases, sample.labels, policy);
            for (const auto l : {neg, pos}) {
                REQUIRE(actual[l].size() == expected[l].size());
                for (std::size_t e = 0; e < actual[l].size(); ++e) {
                    REQUIRE(actual[l][e] == Approx(expected[l][e]).margin(1e-15).epsilon(1e-12));
                }
            }
        }
    }
}

TEST_CASE("the strengths are the same to the last bit on any number of threads",
          "[strength][parallel]") {
    std::mt19937_64 rng{31};
    // Many cases over many features: thousands of elements, so that each pass is cut in blocks.
    reference::Sample sample;
    for (std::size_t i = 0; i < 3000; ++i) {
        std::vector<std::uint32_t> features;
        for (std::uint32_t f = 0; f < 400; ++f) {
            if (rng() % 20 == 0) {
                features.push_back(f);
            }
        }
        sample.cases.push_back(std::move(features));
        sample.labels.push_back(rng() % 3 == 0 ? Label::positive : Label::negative);
    }
    const Partition partition = Partition::build(case_set(sample.cases, sample.labels)).value();
    REQUIRE(partition.size() > 100U);

    for (const SupportPolicy policy : {SupportPolicy::all_cases, SupportPolicy::same_class}) {
        const PerClass expected = hcbr::intrinsic_strength(partition, sample.labels, policy);
        for (const std::size_t threads :
             {std::size_t{2}, std::size_t{3}, std::size_t{16}, std::size_t{0}}) {
            CAPTURE(threads);
            CHECK(hcbr::intrinsic_strength(partition, sample.labels, policy, threads) == expected);
        }
    }
}

TEST_CASE("each class's normalised strengths sum to 1", "[strength]") {
    std::mt19937_64 rng{0x9FB21C651E98DF25ULL};
    for (int trial = 0; trial < 300; ++trial) {
        const auto sample = reference::random_sample(rng);
        const auto partition = partition_of(sample);
        for (const auto policy : {SupportPolicy::all_cases, SupportPolicy::same_class}) {
            const PerClass mu =
                hcbr::normalized(hcbr::intrinsic_strength(partition, sample.labels, policy));
            for (const auto label : {Label::negative, Label::positive}) {
                // A class is present when one of its cases has at least one feature.
                bool present = false;
                for (std::size_t c = 0; c < sample.cases.size(); ++c) {
                    present = present || (sample.labels[c] == label && !sample.cases[c].empty());
                }
                CAPTURE(trial, sample.cases, present);
                CHECK(total(mu[hcbr::index(label)]) == Approx(present ? 1.0 : 0.0).margin(1e-12));
            }
        }
    }
}

TEST_CASE("an element no case of a class contains has no strength toward that class",
          "[strength]") {
    // Feature 0 occurs in the positive case only, feature 2 in the negative case only.
    const reference::Sample sample{.cases = {{0, 1}, {1, 2}},
                                   .labels = {Label::positive, Label::negative}};
    const auto partition = partition_of(sample);
    for (const auto policy : {SupportPolicy::all_cases, SupportPolicy::same_class}) {
        const PerClass strength = hcbr::intrinsic_strength(partition, sample.labels, policy);
        CHECK(strength[neg][0] == 0.0);
        CHECK(strength[pos][0] > 0.0);
        CHECK(strength[pos][2] == 0.0);
        CHECK(strength[neg][2] > 0.0);
        CHECK(strength[pos][1] > 0.0);
        CHECK(strength[neg][1] > 0.0);
    }
}

TEST_CASE("a training set with one class gives the other class no strength", "[strength]") {
    const reference::Sample sample{.cases = {{0, 1}, {1, 2}},
                                   .labels = {Label::positive, Label::positive}};
    const auto partition = partition_of(sample);
    const PerClass mu = hcbr::normalized(
        hcbr::intrinsic_strength(partition, sample.labels, SupportPolicy::all_cases));
    CHECK(total(mu[pos]) == Approx(1.0));
    CHECK(total(mu[neg]) == 0.0);
}
