#include <hcbr/csr.hpp>
#include <hcbr/error.hpp>
#include <hcbr/types.hpp>

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <vector>

using hcbr::Csr;
using hcbr::Errc;

TEST_CASE("an empty csr has no rows and no values", "[csr]") {
    const Csr<int> csr;
    CHECK(csr.rows() == 0U);
    CHECK(csr.nnz() == 0U);
    CHECK(csr.empty());
    CHECK(csr.offsets().size() == 1U);
}

TEST_CASE("rows are returned as they were pushed, empty ones included", "[csr]") {
    Csr<int> csr;
    csr.push_row(std::vector{1, 2, 3});
    csr.push_row(std::vector<int>{});
    csr.push_row(std::vector{4});

    REQUIRE(csr.rows() == 3U);
    CHECK(csr.nnz() == 4U);
    CHECK(std::vector<int>(csr.row(0).begin(), csr.row(0).end()) == std::vector{1, 2, 3});
    CHECK(csr.row(1).empty());
    CHECK(std::vector<int>(csr[2].begin(), csr[2].end()) == std::vector{4});
    CHECK(std::vector<std::size_t>(csr.offsets().begin(), csr.offsets().end()) ==
          std::vector<std::size_t>{0, 3, 3, 4});
}

TEST_CASE("from_parts accepts what push_row would have built", "[csr]") {
    Csr<int> pushed;
    pushed.push_row(std::vector{1, 2});
    pushed.push_row(std::vector{3});

    const auto built = Csr<int>::from_parts({0, 2, 3}, {1, 2, 3});
    REQUIRE(built.has_value());
    CHECK(*built == pushed);
}

TEST_CASE("from_parts rejects arrays that are not a csr", "[csr]") {
    SECTION("no offsets at all") {
        const auto csr = Csr<int>::from_parts({}, {});
        REQUIRE_FALSE(csr.has_value());
        CHECK(csr.error().code == Errc::invalid_csr);
    }
    SECTION("offsets that do not start at zero") {
        CHECK(Csr<int>::from_parts({1, 2}, {7, 8}).error().code == Errc::invalid_csr);
    }
    SECTION("offsets that decrease") {
        CHECK(Csr<int>::from_parts({0, 2, 1, 3}, {7, 8, 9}).error().code == Errc::invalid_csr);
    }
    SECTION("a last offset that is not the number of values") {
        CHECK(Csr<int>::from_parts({0, 2}, {7, 8, 9}).error().code == Errc::invalid_csr);
        CHECK(Csr<int>::from_parts({0, 4}, {7, 8, 9}).error().code == Errc::invalid_csr);
    }
}

TEST_CASE("transpose lists, for each column, the rows that contain it", "[csr]") {
    using hcbr::CaseId;
    using hcbr::ElementId;

    // Three cases over four elements; element 3 is in no case.
    Csr<ElementId> case_elements;
    case_elements.push_row(std::vector{ElementId{0}, ElementId{2}});
    case_elements.push_row(std::vector<ElementId>{});
    case_elements.push_row(std::vector{ElementId{0}, ElementId{1}, ElementId{2}});

    const Csr<CaseId> element_cases = hcbr::transpose<CaseId>(case_elements, 4);

    REQUIRE(element_cases.rows() == 4U);
    CHECK(element_cases.nnz() == case_elements.nnz());
    CHECK(std::vector<CaseId>(element_cases.row(0).begin(), element_cases.row(0).end()) ==
          std::vector{CaseId{0}, CaseId{2}});
    CHECK(std::vector<CaseId>(element_cases.row(1).begin(), element_cases.row(1).end()) ==
          std::vector{CaseId{2}});
    CHECK(std::vector<CaseId>(element_cases.row(2).begin(), element_cases.row(2).end()) ==
          std::vector{CaseId{0}, CaseId{2}});
    CHECK(element_cases.row(3).empty());

    SECTION("transposing twice gives the incidence back") {
        CHECK(hcbr::transpose<ElementId>(element_cases, 3) == case_elements);
    }
}

TEST_CASE("the transpose of nothing has the requested number of empty rows", "[csr]") {
    const Csr<hcbr::ElementId> empty;
    const auto transposed = hcbr::transpose<hcbr::CaseId>(empty, 5);
    CHECK(transposed.rows() == 5U);
    CHECK(transposed.nnz() == 0U);
}
