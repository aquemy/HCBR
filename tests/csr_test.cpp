#include <hcbr/csr.hpp>
#include <hcbr/error.hpp>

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
