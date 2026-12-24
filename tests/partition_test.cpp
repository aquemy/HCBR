#include <hcbr/csr.hpp>
#include <hcbr/error.hpp>
#include <hcbr/partition.hpp>
#include <hcbr/types.hpp>

#include "support.hpp"
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <utility>
#include <vector>

using hcbr::CaseId;
using hcbr::ElementId;
using hcbr::Errc;
using hcbr::FeatureId;
using hcbr::Partition;
using hcbr::test::case_set;
using hcbr::test::numbers;
using hcbr::test::RawCases;

namespace {

using Blocks = std::vector<std::vector<std::uint32_t>>;

/// The partition straight from its definition: features are grouped by the set of cases they
/// occur in. Deliberately naive, and shares nothing with the implementation under test.
/// Blocks are ordered by their smallest feature, and each block is increasing.
Blocks definition(const RawCases& cases) {
    std::map<std::uint32_t, std::vector<std::size_t>> occurs_in;
    for (std::size_t c = 0; c < cases.size(); ++c) {
        for (const auto feature : cases[c]) {
            occurs_in[feature].push_back(c);
        }
    }
    // Features are visited in increasing order, so a block is created when its smallest feature
    // is met: the blocks come out in the order the partition numbers its elements.
    std::map<std::vector<std::size_t>, std::size_t> block_of;
    Blocks blocks;
    for (const auto& [feature, signature] : occurs_in) {
        const auto [entry, created] = block_of.try_emplace(signature, blocks.size());
        if (created) {
            blocks.emplace_back();
        }
        blocks[entry->second].push_back(feature);
    }
    return blocks;
}

Blocks blocks_of(const Partition& partition) {
    Blocks blocks;
    for (std::size_t e = 0; e < partition.size(); ++e) {
        blocks.push_back(numbers(partition.features(ElementId{static_cast<std::uint32_t>(e)})));
    }
    return blocks;
}

Partition build(const RawCases& cases) {
    auto partition = Partition::build(case_set(cases));
    REQUIRE(partition.has_value());
    return std::move(*partition);
}

/// Everything a partition promises, checked against the cases it was built from.
void check_invariants(const Partition& partition, const RawCases& cases) {
    REQUIRE(partition.case_count() == cases.size());

    std::set<std::uint32_t> universe;
    for (const auto& features : cases) {
        universe.insert(features.begin(), features.end());
    }
    CHECK(partition.universe() == universe.size());

    // The elements are non-empty, disjoint, cover the universe, and are numbered by smallest
    // feature.
    std::set<std::uint32_t> covered;
    std::uint32_t previous_smallest = 0;
    for (std::size_t i = 0; i < partition.size(); ++i) {
        const ElementId e{static_cast<std::uint32_t>(i)};
        const auto features = numbers(partition.features(e));
        REQUIRE_FALSE(features.empty());
        CHECK(partition.cardinality(e) == features.size());
        CHECK(std::ranges::is_sorted(features));
        if (i > 0) {
            CHECK(features.front() > previous_smallest);
        }
        previous_smallest = features.front();
        for (const auto feature : features) {
            CHECK(covered.insert(feature).second);
            CHECK(partition.element_of(FeatureId{feature}) == e);
        }
        CHECK_FALSE(partition.cases(e).empty());
    }
    CHECK(covered == universe);

    // Every case is the disjoint union of its elements, which are listed in increasing order.
    std::size_t incidences = 0;
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const CaseId c{static_cast<std::uint32_t>(i)};
        const auto elements = numbers(partition.elements(c));
        CHECK(std::ranges::adjacent_find(elements, std::greater_equal{}) == elements.end());
        std::vector<std::uint32_t> united;
        for (const auto e : partition.elements(c)) {
            const auto features = numbers(partition.features(e));
            united.insert(united.end(), features.begin(), features.end());
            // The two incidence arrays say the same thing.
            CHECK(std::ranges::binary_search(partition.cases(e), c));
        }
        std::ranges::sort(united);
        CHECK(united == cases[i]);
        incidences += elements.size();
    }
    CHECK(partition.element_cases().nnz() == incidences);

    // Features that occur nowhere have no element.
    for (std::size_t f = 0; f < partition.feature_map().size(); ++f) {
        if (!universe.contains(static_cast<std::uint32_t>(f))) {
            CHECK(partition.feature_map()[f] == Partition::no_element);
        }
    }
}

/// Random cases over a small universe, so that features often share a signature and elements
/// with several features are common.
RawCases random_cases(std::mt19937_64& rng) {
    const auto universe = 1 + (rng() % 24);
    const auto count = rng() % 10;
    const auto density = 1 + (rng() % 9); // out of 10
    RawCases cases(count);
    for (auto& features : cases) {
        for (std::uint32_t f = 0; f < universe; ++f) {
            if (rng() % 10 < density) {
                features.push_back(f);
            }
        }
    }
    return cases;
}

} // namespace

TEST_CASE("no case, no element", "[partition]") {
    const auto partition = build({});
    CHECK(partition.empty());
    CHECK(partition.case_count() == 0U);
    CHECK(partition.universe() == 0U);
    CHECK(partition.feature_map().empty());
    CHECK(partition == Partition{});
}

TEST_CASE("one case is one element", "[partition]") {
    const RawCases cases{{2, 5, 9}};
    const auto partition = build(cases);
    CHECK(blocks_of(partition) == Blocks{{2, 5, 9}});
    CHECK(numbers(partition.elements(CaseId{0})) == std::vector<std::uint32_t>{0});
    CHECK(numbers(partition.cases(ElementId{0})) == std::vector<std::uint32_t>{0});
    check_invariants(partition, cases);
}

TEST_CASE("two overlapping cases give their intersection and both differences", "[partition]") {
    const RawCases cases{{1, 2, 3, 4}, {3, 4, 5}};
    const auto partition = build(cases);
    CHECK(blocks_of(partition) == Blocks{{1, 2}, {3, 4}, {5}});
    CHECK(numbers(partition.elements(CaseId{0})) == std::vector<std::uint32_t>{0, 1});
    CHECK(numbers(partition.elements(CaseId{1})) == std::vector<std::uint32_t>{1, 2});
    CHECK(numbers(partition.cases(ElementId{1})) == std::vector<std::uint32_t>{0, 1});
    check_invariants(partition, cases);
}

TEST_CASE("a case inside another one splits it", "[partition]") {
    const RawCases cases{{0, 1, 2, 3}, {1, 2}};
    const auto partition = build(cases);
    CHECK(blocks_of(partition) == Blocks{{0, 3}, {1, 2}});
    check_invariants(partition, cases);
}

TEST_CASE("repeated and empty cases do not change the partition", "[partition]") {
    const RawCases cases{{1, 2}, {}, {1, 2}, {2, 3}, {}};
    const auto partition = build(cases);
    CHECK(blocks_of(partition) == Blocks{{1}, {2}, {3}});
    CHECK(partition.elements(CaseId{1}).empty());
    CHECK(numbers(partition.cases(ElementId{0})) == std::vector<std::uint32_t>{0, 2});
    check_invariants(partition, cases);
}

TEST_CASE("a feature that occurs in no case has no element", "[partition]") {
    const auto partition = build({{0, 4}});
    CHECK(partition.element_of(FeatureId{0}) == ElementId{0});
    CHECK_FALSE(partition.element_of(FeatureId{2}).has_value());
    CHECK_FALSE(partition.element_of(FeatureId{5}).has_value()); // beyond every id seen
    CHECK(partition.feature_map().size() == 5U);
}

TEST_CASE("the three cases of the paper's example give its seven elements", "[partition]") {
    // Seven elements of sizes (2, 1, 2, 3, 1, 2, 3), laid out on consecutive features, with
    //   x1 = e1 + e2 + e3 + e6,  x2 = e3 + e5 + e6 + e7,  x3 = e2 + e3 + e4 + e5.
    const Blocks e{{0, 1}, {2}, {3, 4}, {5, 6, 7}, {8}, {9, 10}, {11, 12, 13}};
    const auto unite = [&e](std::initializer_list<std::size_t> indices) {
        std::vector<std::uint32_t> features;
        for (const auto i : indices) {
            features.insert(features.end(), e[i].begin(), e[i].end());
        }
        std::ranges::sort(features);
        return features;
    };
    const RawCases cases{unite({0, 1, 2, 5}), unite({2, 4, 5, 6}), unite({1, 2, 3, 4})};

    const auto partition = build(cases);
    CHECK(blocks_of(partition) == e);
    CHECK(partition.universe() == 14U);
    CHECK(numbers(partition.elements(CaseId{0})) == std::vector<std::uint32_t>{0, 1, 2, 5});
    CHECK(numbers(partition.elements(CaseId{1})) == std::vector<std::uint32_t>{2, 4, 5, 6});
    CHECK(numbers(partition.elements(CaseId{2})) == std::vector<std::uint32_t>{1, 2, 3, 4});
    // d(e): the cases each element belongs to.
    CHECK(numbers(partition.cases(ElementId{2})) == std::vector<std::uint32_t>{0, 1, 2});
    CHECK(numbers(partition.cases(ElementId{3})) == std::vector<std::uint32_t>{2});
    CHECK(numbers(partition.cases(ElementId{5})) == std::vector<std::uint32_t>{0, 1});
    check_invariants(partition, cases);
}

TEST_CASE("sliding windows are the worst case: one element per feature", "[partition]") {
    // Case i holds the features i .. i + width - 1. With at least `width` cases, no two features
    // occur in the same cases.
    constexpr std::uint32_t count = 200;
    constexpr std::uint32_t width = 17;
    RawCases cases(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        cases[i].resize(width);
        std::iota(cases[i].begin(), cases[i].end(), i);
    }
    const auto partition = build(cases);
    CHECK(partition.size() == count + width - 1);
    CHECK(partition.universe() == partition.size());
    check_invariants(partition, cases);
}

TEST_CASE("the partition is the one the definition gives, on random cases", "[partition]") {
    std::mt19937_64 rng{0x9E3779B97F4A7C15ULL};
    for (int trial = 0; trial < 2000; ++trial) {
        const RawCases cases = random_cases(rng);
        CAPTURE(trial, cases);
        const auto partition = build(cases);
        REQUIRE(blocks_of(partition) == definition(cases));
        check_invariants(partition, cases);
    }
}

TEST_CASE("the order of the cases does not change the partition", "[partition]") {
    std::mt19937_64 rng{0xD1B54A32D192ED03ULL};
    for (int trial = 0; trial < 500; ++trial) {
        const RawCases cases = random_cases(rng);
        std::vector<std::size_t> order(cases.size());
        for (std::size_t i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        std::ranges::shuffle(order, rng);
        RawCases shuffled;
        for (const auto i : order) {
            shuffled.push_back(cases[i]);
        }
        CAPTURE(trial, cases, order);

        const auto original = build(cases);
        const auto permuted = build(shuffled);
        // Same elements with the same numbers ...
        REQUIRE(std::ranges::equal(original.feature_map(), permuted.feature_map()));
        REQUIRE(original.element_features() == permuted.element_features());
        // ... and each case keeps its elements, wherever it moved to.
        for (std::size_t position = 0; position < order.size(); ++position) {
            const CaseId moved{static_cast<std::uint32_t>(position)};
            const CaseId source{static_cast<std::uint32_t>(order[position])};
            REQUIRE(std::ranges::equal(permuted.elements(moved), original.elements(source)));
        }
    }
}

TEST_CASE("feature ids too sparse for a dense map are refused", "[partition]") {
    // One case with one feature whose id is close to the 32-bit limit: the map would need
    // gigabytes for a single feature.
    const auto partition = Partition::build(case_set({{4'000'000'000U}}));
    REQUIRE_FALSE(partition.has_value());
    CHECK(partition.error().code == Errc::out_of_range);
    CHECK(partition.error().message.starts_with("feature ids are too sparse"));
}

TEST_CASE("large ids are fine when the data is large too", "[partition]") {
    // Ids up to a million are always accepted, whatever the amount of data.
    const RawCases cases{{5, 999'999}, {999'999}};
    const auto partition = build(cases);
    CHECK(blocks_of(partition) == Blocks{{5}, {999'999}});
}

TEST_CASE("a partition is assembled back from the two arrays that determine it", "[partition]") {
    std::mt19937_64 rng{0xA0761D6478BD642FULL};
    for (int trial = 0; trial < 500; ++trial) {
        RawCases cases(1 + (rng() % 10));
        for (auto& features : cases) {
            for (std::uint32_t f = 0; f < 24; ++f) {
                if (rng() % 3 == 0) {
                    features.push_back(f);
                }
            }
        }
        const auto built = Partition::build(case_set(cases));
        REQUIRE(built.has_value());
        const auto map = built->feature_map();
        const auto assembled =
            Partition::from_parts({map.begin(), map.end()}, built->case_elements());
        CAPTURE(trial, cases);
        REQUIRE(assembled.has_value());
        REQUIRE(*assembled == *built);
    }
}

TEST_CASE("arrays that do not describe a partition are refused", "[partition]") {
    using Elements = hcbr::Csr<ElementId>;
    const auto none = Partition::no_element;
    const auto rows = [](std::vector<std::size_t> offsets,
                         const std::vector<std::uint32_t>& values) {
        std::vector<ElementId> elements;
        elements.reserve(values.size());
        for (const auto value : values) {
            elements.emplace_back(value);
        }
        auto csr = Elements::from_parts(std::move(offsets), std::move(elements));
        REQUIRE(csr.has_value());
        return std::move(*csr);
    };
    const auto refused = [](const hcbr::Result<Partition>& result) {
        return !result.has_value() && result.error().code == Errc::invalid_model &&
               !result.error().message.empty();
    };

    // Two cases, {0, 1} and {1, 2}: elements {0}, {1}, {2}.
    REQUIRE(Partition::from_parts({0, 1, 2}, rows({0, 2, 4}, {0, 1, 1, 2})).has_value());
    // A feature in no case is fine.
    REQUIRE(Partition::from_parts({0, none, 1}, rows({0, 1, 2}, {0, 1})).has_value());
    // No case and no feature: the empty partition.
    REQUIRE(Partition::from_parts({}, rows({0}, {})).has_value());

    SECTION("elements not numbered in the order they appear") {
        CHECK(refused(Partition::from_parts({1, 0, 2}, rows({0, 2, 4}, {0, 1, 1, 2}))));
        CHECK(refused(Partition::from_parts({0, 2, 1}, rows({0, 2, 4}, {0, 1, 1, 2}))));
    }
    SECTION("a case that names an element that does not exist") {
        CHECK(refused(Partition::from_parts({0, 1, 2}, rows({0, 2, 4}, {0, 1, 1, 3}))));
    }
    SECTION("the elements of a case out of order, or repeated") {
        CHECK(refused(Partition::from_parts({0, 1, 2}, rows({0, 2, 4}, {1, 0, 1, 2}))));
        CHECK(refused(Partition::from_parts({0, 1, 2}, rows({0, 2, 4}, {0, 0, 1, 2}))));
    }
    SECTION("an element that no case contains") {
        CHECK(refused(Partition::from_parts({0, 1, 2}, rows({0, 2}, {0, 1}))));
    }
}
