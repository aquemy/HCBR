#include <hcbr/types.hpp>

#include <catch2/catch_test_macros.hpp>

#include <type_traits>

using hcbr::CaseId;
using hcbr::ElementId;
using hcbr::FeatureId;
using hcbr::Label;

TEST_CASE("an id orders and compares like the number it wraps", "[types]") {
    CHECK(FeatureId{3} == FeatureId{3});
    CHECK(FeatureId{3} != FeatureId{4});
    CHECK(FeatureId{3} < FeatureId{4});
    CHECK(FeatureId{} == FeatureId{0});
    CHECK(FeatureId{7}.value() == 7U);
    CHECK(FeatureId{7}.index() == 7U);
}

TEST_CASE("ids of different kinds do not convert into each other", "[types]") {
    STATIC_CHECK_FALSE(std::is_convertible_v<FeatureId, CaseId>);
    STATIC_CHECK_FALSE(std::is_constructible_v<ElementId, FeatureId>);
    STATIC_CHECK_FALSE(std::is_convertible_v<unsigned, FeatureId>);
    STATIC_CHECK(std::is_constructible_v<FeatureId, unsigned>);
}

TEST_CASE("labels index per-class arrays", "[types]") {
    CHECK(hcbr::index(Label::negative) == 0U);
    CHECK(hcbr::index(Label::positive) == 1U);
    CHECK(hcbr::label_count == 2U);
}
