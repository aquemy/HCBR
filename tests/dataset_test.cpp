#include <hcbr/csr.hpp>
#include <hcbr/dataset.hpp>
#include <hcbr/error.hpp>
#include <hcbr/types.hpp>

#include "support.hpp"
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <initializer_list>
#include <vector>

using hcbr::CaseId;
using hcbr::CasePolicy;
using hcbr::CaseSet;
using hcbr::Csr;
using hcbr::Errc;
using hcbr::FeatureId;
using hcbr::Label;
using hcbr::test::ids;
using hcbr::test::numbers;

namespace {

Csr<FeatureId> rows(std::initializer_list<std::initializer_list<std::uint32_t>> cases) {
    Csr<FeatureId> csr;
    for (const auto features : cases) {
        csr.push_row(ids(features));
    }
    return csr;
}

} // namespace

TEST_CASE("a strictly increasing list of features is canonical", "[dataset]") {
    CHECK(hcbr::is_canonical(ids({})));
    CHECK(hcbr::is_canonical(ids({5})));
    CHECK(hcbr::is_canonical(ids({1, 2, 9})));
    CHECK_FALSE(hcbr::is_canonical(ids({2, 1})));
    CHECK_FALSE(hcbr::is_canonical(ids({1, 1})));
    CHECK_FALSE(hcbr::is_canonical(ids({1, 3, 3, 4})));
}

TEST_CASE("normalize_case leaves a canonical case as it is, under either policy", "[dataset]") {
    for (const auto policy : {CasePolicy::strict, CasePolicy::repair}) {
        auto features = ids({2, 5, 11});
        REQUIRE(hcbr::normalize_case(features, policy).has_value());
        CHECK(numbers(features) == std::vector<std::uint32_t>{2, 5, 11});
    }
}

TEST_CASE("a case without features is canonical under either policy", "[dataset]") {
    for (const auto policy : {CasePolicy::strict, CasePolicy::repair}) {
        std::vector<FeatureId> features;
        CHECK(hcbr::normalize_case(features, policy).has_value());
        CHECK(features.empty());
    }
}

TEST_CASE("strict refuses a case that is not canonical and says which id is wrong", "[dataset]") {
    SECTION("ids out of order") {
        auto features = ids({7, 3, 5});
        const auto result = hcbr::normalize_case(features, CasePolicy::strict);
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error().code == Errc::invalid_case);
        CHECK(result.error().message == "feature id 3 follows 7; ids must be strictly increasing");
    }
    SECTION("a repeated id") {
        auto features = ids({3, 5, 5, 8});
        const auto result = hcbr::normalize_case(features, CasePolicy::strict);
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error().code == Errc::invalid_case);
        CHECK(result.error().message == "feature id 5 occurs more than once");
    }
}

TEST_CASE("repair sorts the ids and drops the repeats", "[dataset]") {
    auto features = ids({7, 3, 5, 3, 7, 7});
    REQUIRE(hcbr::normalize_case(features, CasePolicy::repair).has_value());
    CHECK(numbers(features) == std::vector<std::uint32_t>{3, 5, 7});
    CHECK(hcbr::is_canonical(features));
}

TEST_CASE("a case set exposes its cases, labels and summary counts", "[dataset]") {
    const auto set = CaseSet::from_parts(rows({{1, 4}, {}, {0, 4, 9}}),
                                         {Label::positive, Label::negative, Label::positive});
    REQUIRE(set.has_value());
    CHECK(set->size() == 3U);
    CHECK_FALSE(set->empty());
    CHECK(set->nnz() == 5U);
    CHECK(set->feature_bound() == 10U);
    CHECK(set->count(Label::positive) == 2U);
    CHECK(set->count(Label::negative) == 1U);
    CHECK(numbers(set->features(CaseId{0})) == std::vector<std::uint32_t>{1, 4});
    CHECK(set->features(CaseId{1}).empty());
    CHECK(set->label(CaseId{1}) == Label::negative);
    CHECK(set->labels().size() == 3U);
}

TEST_CASE("an empty case set is valid", "[dataset]") {
    const auto set = CaseSet::from_parts({}, {});
    REQUIRE(set.has_value());
    CHECK(set->empty());
    CHECK(set->feature_bound() == 0U);
    CHECK(*set == CaseSet{});
}

TEST_CASE("a case set refuses parts that break its invariants", "[dataset]") {
    SECTION("more cases than labels") {
        const auto set = CaseSet::from_parts(rows({{1}, {2}}), {Label::positive});
        REQUIRE_FALSE(set.has_value());
        CHECK(set.error().code == Errc::size_mismatch);
    }
    SECTION("a case that is out of order") {
        const auto set =
            CaseSet::from_parts(rows({{1, 2}, {5, 3}}), {Label::positive, Label::negative});
        REQUIRE_FALSE(set.has_value());
        CHECK(set.error().code == Errc::invalid_case);
        CHECK(set.error().message.starts_with("case 1:"));
    }
    SECTION("a case with a repeated feature") {
        const auto set = CaseSet::from_parts(rows({{4, 4}}), {Label::positive});
        REQUIRE_FALSE(set.has_value());
        CHECK(set.error().code == Errc::invalid_case);
    }
    SECTION("a label that is neither class") {
        // A value outside the enumeration is what a careless cast or a corrupt file produces.
        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
        const auto set = CaseSet::from_parts(rows({{1}}), {static_cast<Label>(2)});
        REQUIRE_FALSE(set.has_value());
        CHECK(set.error().code == Errc::invalid_label);
    }
}
