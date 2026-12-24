#include <hcbr/detail/random.hpp>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <vector>

using hcbr::detail::SplitMix64;

TEST_CASE("SplitMix64 gives the published sequences", "[random]") {
    // Outputs of the reference implementation (splitmix64.c, Vigna) for two seeds.
    SplitMix64 a{1234567};
    CHECK(a() == 6457827717110365317ULL);
    CHECK(a() == 3203168211198807973ULL);
    CHECK(a() == 9817491932198370423ULL);
    CHECK(a() == 4593380528125082431ULL);
    CHECK(a() == 16408922859458223821ULL);

    SplitMix64 b{0};
    CHECK(b() == 0xE220A8397B1DCDAFULL);
    CHECK(b() == 0x6E789E6AA1B965F4ULL);
    CHECK(b() == 0x06C45D188009454FULL);
}

TEST_CASE("below() stays under its bound and reaches every value", "[random]") {
    SplitMix64 rng{42};
    for (const std::uint64_t bound : {1ULL, 2ULL, 3ULL, 7ULL, 1000ULL}) {
        std::vector<int> seen(bound, 0);
        for (int i = 0; i < 20'000; ++i) {
            const auto value = rng.below(bound);
            REQUIRE(value < bound);
            ++seen[value];
        }
        CHECK(std::ranges::none_of(seen, [](int count) { return count == 0; }));
    }
}

TEST_CASE("below() is uniform", "[random]") {
    // 600,000 draws in 6 cells: each expects 100,000 with a standard deviation of about 289.
    // A bound of 2,000 is seven standard deviations: it fails for a biased generator, and not
    // by chance.
    SplitMix64 rng{7};
    std::array<int, 6> counts{};
    for (int i = 0; i < 600'000; ++i) {
        ++counts.at(rng.below(6));
    }
    for (const int count : counts) {
        CHECK(std::abs(count - 100'000) < 2'000);
    }
}

TEST_CASE("unit_interval maps to [0, 1)", "[random]") {
    CHECK(hcbr::detail::unit_interval(0) == 0.0);
    CHECK(hcbr::detail::unit_interval(~std::uint64_t{0}) < 1.0);
    CHECK(hcbr::detail::unit_interval(~std::uint64_t{0}) > 0.999999999);
    CHECK(hcbr::detail::unit_interval(std::uint64_t{1} << 63U) == 0.5);
}

TEST_CASE("shuffle permutes, and the same seed gives the same permutation", "[random]") {
    std::vector<int> values(50);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<int>(i);
    }
    const std::vector<int> sorted = values;

    SplitMix64 rng{99};
    hcbr::detail::shuffle(std::span<int>{values}, rng);
    CHECK(values != sorted);
    CHECK(std::ranges::is_permutation(values, sorted));

    std::vector<int> again = sorted;
    SplitMix64 same{99};
    hcbr::detail::shuffle(std::span<int>{again}, same);
    CHECK(again == values);

    std::vector<int> other = sorted;
    SplitMix64 different{100};
    hcbr::detail::shuffle(std::span<int>{other}, different);
    CHECK(other != values);
}

TEST_CASE("shuffle of nothing or of one value does nothing", "[random]") {
    SplitMix64 rng{1};
    std::vector<int> none;
    hcbr::detail::shuffle(std::span<int>{none}, rng);
    CHECK(none.empty());
    std::vector<int> one{5};
    hcbr::detail::shuffle(std::span<int>{one}, rng);
    CHECK(one == std::vector<int>{5});
}
