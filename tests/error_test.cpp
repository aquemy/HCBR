#include <hcbr/error.hpp>

#include <catch2/catch_test_macros.hpp>

using hcbr::Errc;
using hcbr::Error;

TEST_CASE("an error describes itself with as much location as it has", "[error]") {
    CHECK(Error{Errc::parse, "bad token"}.describe() == "parse: bad token");
    CHECK(Error{Errc::parse, "bad token", {}, 3}.describe() == "line 3: parse: bad token");
    CHECK(Error{Errc::io, "cannot open", "cases.txt"}.describe() == "cases.txt: io: cannot open");
    CHECK(Error{Errc::parse, "bad token", "cases.txt", 12}.describe() ==
          "cases.txt:12: parse: bad token");
}

TEST_CASE("fail builds the error side of a result", "[error]") {
    const hcbr::Result<int> result = hcbr::fail(Errc::out_of_range, "too big");
    REQUIRE_FALSE(result.has_value());
    CHECK(result.error().code == Errc::out_of_range);
    CHECK(result.error().message == "too big");
}

TEST_CASE("every error code has a distinct name", "[error]") {
    CHECK(hcbr::to_string(Errc::io) == "io");
    CHECK(hcbr::to_string(Errc::parse) == "parse");
    CHECK(hcbr::to_string(Errc::out_of_range) == "out_of_range");
    CHECK(hcbr::to_string(Errc::invalid_case) == "invalid_case");
    CHECK(hcbr::to_string(Errc::invalid_label) == "invalid_label");
    CHECK(hcbr::to_string(Errc::size_mismatch) == "size_mismatch");
    CHECK(hcbr::to_string(Errc::invalid_csr) == "invalid_csr");
    CHECK(hcbr::to_string(Errc::invalid_argument) == "invalid_argument");
    CHECK(hcbr::to_string(Errc::invalid_model) == "invalid_model");
}
