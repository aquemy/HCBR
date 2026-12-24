#include <hcbr/version.hpp>

#include <catch2/catch_test_macros.hpp>

#include <string>

TEST_CASE("the linked library is the one the headers describe", "[version]") {
    CHECK(hcbr::library_version() == hcbr::version_string);
}

TEST_CASE("the version string is major.minor.patch", "[version]") {
    const std::string expected = std::to_string(hcbr::version_major) + "." +
                                 std::to_string(hcbr::version_minor) + "." +
                                 std::to_string(hcbr::version_patch);
    CHECK(hcbr::version_string == expected);
}
