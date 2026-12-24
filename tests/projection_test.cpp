#include <hcbr/partition.hpp>
#include <hcbr/projection.hpp>
#include <hcbr/types.hpp>

#include "reference.hpp"
#include "support.hpp"
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

using hcbr::ElementId;
using hcbr::Overlap;
using hcbr::Partition;
using hcbr::Projector;
using hcbr::test::case_set;
using hcbr::test::ids;
using hcbr::test::RawCases;
namespace reference = hcbr::test::reference;

namespace {

Partition build(const RawCases& cases) {
    auto partition = Partition::build(case_set(cases));
    REQUIRE(partition.has_value());
    return std::move(*partition);
}

std::vector<Overlap> overlaps_of(const hcbr::Projection& projection) {
    return {projection.overlaps.begin(), projection.overlaps.end()};
}

} // namespace

TEST_CASE("a training case projects on its own elements, each one entirely", "[projection]") {
    // Elements: {1, 2}, {3, 4}, {5}.
    const auto partition = build({{1, 2, 3, 4}, {3, 4, 5}});
    Projector projector;

    const auto projection = projector.project(partition, ids({1, 2, 3, 4}));
    CHECK(overlaps_of(projection) == std::vector<Overlap>{{ElementId{0}, 2}, {ElementId{1}, 2}});
    CHECK(projection.size == 4U);
    CHECK(projection.discretionary == 0U);
}

TEST_CASE("a new case can meet an element in part and bring unknown features", "[projection]") {
    const auto partition = build({{1, 2, 3, 4}, {3, 4, 5}});
    Projector projector;

    // 0 and 7 are in no training case, 99 is beyond every id the partition has seen.
    const auto projection = projector.project(partition, ids({0, 2, 4, 5, 7, 99}));
    CHECK(overlaps_of(projection) ==
          std::vector<Overlap>{{ElementId{0}, 1}, {ElementId{1}, 1}, {ElementId{2}, 1}});
    CHECK(projection.size == 6U);
    CHECK(projection.discretionary == 3U);
}

TEST_CASE("a case that shares nothing with the training set has an empty projection",
          "[projection]") {
    const auto partition = build({{1, 2}});
    Projector projector;

    const auto unknown = projector.project(partition, ids({7, 8, 9}));
    CHECK(unknown.overlaps.empty());
    CHECK(unknown.size == 3U);
    CHECK(unknown.discretionary == 3U);

    const auto empty = projector.project(partition, {});
    CHECK(empty.overlaps.empty());
    CHECK(empty.size == 0U);
    CHECK(empty.discretionary == 0U);
}

TEST_CASE("a projector can be reused, on the same partition and on another", "[projection]") {
    const auto first = build({{1, 2, 3, 4}, {3, 4, 5}});
    const auto second = build({{0, 1}, {1}, {2, 3, 4, 5, 6}});
    Projector projector;

    for (int round = 0; round < 3; ++round) {
        CHECK(overlaps_of(projector.project(first, ids({3, 4, 5}))) ==
              std::vector<Overlap>{{ElementId{1}, 2}, {ElementId{2}, 1}});
        CHECK(overlaps_of(projector.project(first, ids({5}))) ==
              std::vector<Overlap>{{ElementId{2}, 1}});
        // Elements of `second`: {0}, {1}, {2, 3, 4, 5, 6}.
        CHECK(overlaps_of(projector.project(second, ids({1, 5, 6}))) ==
              std::vector<Overlap>{{ElementId{1}, 1}, {ElementId{2}, 2}});
    }
}

TEST_CASE("the overlaps are the intersections with the elements, on random cases", "[projection]") {
    std::mt19937_64 rng{0xA0761D6478BD642FULL};
    Projector projector;
    for (int trial = 0; trial < 1000; ++trial) {
        const auto sample = reference::random_sample(rng);
        const auto query = reference::random_sample(rng, 1).cases.front();
        CAPTURE(trial, sample.cases, query);

        const auto partition = build(sample.cases);
        const auto blocks = reference::elements(sample.cases);
        std::vector<hcbr::FeatureId> features;
        for (const auto f : query) {
            features.emplace_back(f);
        }
        const auto projection = projector.project(partition, features);

        std::vector<std::uint32_t> counts(blocks.size(), 0);
        std::size_t known = 0;
        for (const Overlap& overlap : projection.overlaps) {
            REQUIRE(counts[overlap.element.index()] == 0U); // each element appears once
            counts[overlap.element.index()] = overlap.count;
            known += overlap.count;
        }
        for (std::size_t e = 0; e < blocks.size(); ++e) {
            REQUIRE(static_cast<double>(counts[e]) == reference::common(query, blocks[e]));
        }
        REQUIRE(projection.size == query.size());
        REQUIRE(projection.discretionary == query.size() - known);
    }
}
