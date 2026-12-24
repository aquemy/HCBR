#include <hcbr/metrics.hpp>
#include <hcbr/types.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

using Catch::Approx;
using hcbr::ConfusionMatrix;
using hcbr::Label;

TEST_CASE("the confusion matrix files each prediction in its cell", "[metrics]") {
    ConfusionMatrix m;
    m.add(Label::positive, Label::positive);
    m.add(Label::positive, Label::positive);
    m.add(Label::negative, Label::positive);
    m.add(Label::negative, Label::negative);
    m.add(Label::positive, Label::negative);
    CHECK(m ==
          ConfusionMatrix{
              .true_positive = 2, .false_positive = 1, .true_negative = 1, .false_negative = 1});
    CHECK(m.total() == 5U);
}

TEST_CASE("the metrics of a known matrix", "[metrics]") {
    // TP 6, FP 2, TN 9, FN 3.
    const ConfusionMatrix m{
        .true_positive = 6, .false_positive = 2, .true_negative = 9, .false_negative = 3};
    CHECK(hcbr::accuracy(m) == Approx(15.0 / 20));
    CHECK(hcbr::precision(m) == Approx(6.0 / 8));
    CHECK(hcbr::recall(m) == Approx(6.0 / 9));
    CHECK(hcbr::specificity(m) == Approx(9.0 / 11));
    CHECK(hcbr::f1(m) == Approx(12.0 / 17));
    // (6*9 - 2*3) / sqrt(8 * 9 * 11 * 12)
    CHECK(hcbr::matthews(m) == Approx(48.0 / std::sqrt(9504.0)));
}

TEST_CASE("the Matthews coefficient is 1, -1 and 0 where it should be", "[metrics]") {
    CHECK(hcbr::matthews(
              {.true_positive = 5, .false_positive = 0, .true_negative = 7, .false_negative = 0}) ==
          Approx(1.0));
    CHECK(hcbr::matthews(
              {.true_positive = 0, .false_positive = 7, .true_negative = 0, .false_negative = 5}) ==
          Approx(-1.0));
    // Predictions independent of the truth: half of each class predicted positive.
    CHECK(hcbr::matthews(
              {.true_positive = 4, .false_positive = 6, .true_negative = 6, .false_negative = 4}) ==
          Approx(0.0).margin(1e-15));
}

TEST_CASE("a ratio with an empty denominator is 0", "[metrics]") {
    const ConfusionMatrix nothing;
    CHECK(hcbr::accuracy(nothing) == 0.0);
    CHECK(hcbr::precision(nothing) == 0.0);
    CHECK(hcbr::recall(nothing) == 0.0);
    CHECK(hcbr::specificity(nothing) == 0.0);
    CHECK(hcbr::f1(nothing) == 0.0);
    CHECK(hcbr::matthews(nothing) == 0.0);

    // Everything predicted negative: no predicted positive, so precision and Matthews have none.
    const ConfusionMatrix all_negative{
        .true_positive = 0, .false_positive = 0, .true_negative = 8, .false_negative = 2};
    CHECK(hcbr::precision(all_negative) == 0.0);
    CHECK(hcbr::matthews(all_negative) == 0.0);
    CHECK(hcbr::accuracy(all_negative) == Approx(0.8));
}

TEST_CASE("counts far beyond 32 bits do not overflow", "[metrics]") {
    // The product of the four marginal sums is about 1e41 here, past the range of a 64-bit
    // integer by a factor of 1e22.
    constexpr std::uint64_t big = 10'000'000'000ULL;
    const ConfusionMatrix m{.true_positive = 4 * big,
                            .false_positive = big,
                            .true_negative = 4 * big,
                            .false_negative = big};
    CHECK(hcbr::accuracy(m) == Approx(0.8));
    // (16 - 1) / sqrt(5 * 5 * 5 * 5) = 15 / 25
    CHECK(hcbr::matthews(m) == Approx(0.6));
}

TEST_CASE("the Matthews coefficient is exact at its two ends", "[metrics]") {
    // Not "close to": a perfect classifier scores 1 and one that is always wrong scores -1, for
    // counts whose square roots are not exact as well.
    constexpr std::array<std::size_t, 7> positives{1, 2, 3, 7, 241, 50'859, 99'999'989};
    constexpr std::array<std::size_t, 6> negatives{1, 2, 5, 458, 194'198, 4'000'000'007};
    for (const std::size_t positive : positives) {
        for (const std::size_t negative : negatives) {
            CAPTURE(positive, negative);
            CHECK(hcbr::matthews({.true_positive = positive,
                                  .false_positive = 0,
                                  .true_negative = negative,
                                  .false_negative = 0}) == 1.0);
            CHECK(hcbr::matthews({.true_positive = 0,
                                  .false_positive = negative,
                                  .true_negative = 0,
                                  .false_negative = positive}) == -1.0);
        }
    }
}

TEST_CASE("the Matthews coefficient never leaves [-1, 1]", "[metrics]") {
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    const auto next = [&state](std::uint64_t bound) {
        state = (state * 6364136223846793005ULL) + 1442695040888963407ULL;
        const std::size_t value = (state >> 33U) % bound;
        return value;
    };
    for (int trial = 0; trial < 20'000; ++trial) {
        const hcbr::ConfusionMatrix m{.true_positive = next(1000),
                                      .false_positive = next(4),
                                      .true_negative = next(1000),
                                      .false_negative = next(4)};
        const double value = hcbr::matthews(m);
        CAPTURE(m.true_positive, m.false_positive, m.true_negative, m.false_negative);
        REQUIRE(value >= -1.0);
        REQUIRE(value <= 1.0);
    }
}
