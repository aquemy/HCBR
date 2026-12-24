#include <hcbr/dataset.hpp>
#include <hcbr/error.hpp>
#include <hcbr/io.hpp>
#include <hcbr/types.hpp>

#include "support.hpp"
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

using hcbr::CaseId;
using hcbr::Errc;
using hcbr::Label;
using hcbr::test::numbers;

namespace {

using Rows = std::vector<std::vector<std::uint32_t>>;

Rows parsed_rows(std::string_view text) {
    const auto cases = hcbr::parse_cases(text);
    REQUIRE(cases.has_value());
    Rows rows;
    for (std::size_t i = 0; i < cases->rows(); ++i) {
        rows.push_back(numbers(cases->row(i)));
    }
    return rows;
}

/// A directory that exists for the duration of one test.
class TempDir {
public:
    TempDir()
        : path_{std::filesystem::temp_directory_path() /
                ("hcbr-test-" + std::to_string(std::random_device{}()))} {
        std::filesystem::create_directories(path_);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    TempDir(TempDir&&) = delete;
    TempDir& operator=(TempDir&&) = delete;

    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    [[nodiscard]] std::filesystem::path write(std::string_view name,
                                              std::string_view content) const {
        const auto file = path_ / name;
        std::ofstream out{file, std::ios::binary};
        out << content;
        return file;
    }

    [[nodiscard]] const std::filesystem::path& path() const noexcept {
        return path_;
    }

private:
    std::filesystem::path path_;
};

} // namespace

TEST_CASE("cases are one line each, ids separated by blanks", "[io]") {
    CHECK(parsed_rows("1 2 3\n4 5\n") == Rows{{1, 2, 3}, {4, 5}});
}

TEST_CASE("the last line counts with or without a line ending", "[io]") {
    CHECK(parsed_rows("1 2\n7") == Rows{{1, 2}, {7}});
    CHECK(parsed_rows("1 2\n7\n") == Rows{{1, 2}, {7}});
    CHECK(parsed_rows("").empty());
}

TEST_CASE("an empty line is a case without features", "[io]") {
    CHECK(parsed_rows("1\n\n2\n") == Rows{{1}, {}, {2}});
    CHECK(parsed_rows("\n") == Rows{{}});
    CHECK(parsed_rows("   \n") == Rows{{}});
}

TEST_CASE("tabs, repeated blanks and CRLF are accepted", "[io]") {
    CHECK(parsed_rows("1\t2   3 \r\n  10 20\r\n") == Rows{{1, 2, 3}, {10, 20}});
}

TEST_CASE("the full 32-bit range of ids is accepted", "[io]") {
    CHECK(parsed_rows("0 4294967295\n") == Rows{{0, 4294967295U}});
}

TEST_CASE("malformed cases are refused with their line number", "[io]") {
    SECTION("a word") {
        const auto cases = hcbr::parse_cases("1 2\n3 four 5\n", hcbr::CasePolicy::strict, "c.txt");
        REQUIRE_FALSE(cases.has_value());
        CHECK(cases.error().code == Errc::parse);
        CHECK(cases.error().line == 2U);
        CHECK(cases.error().source == "c.txt");
        CHECK(cases.error().describe() ==
              "c.txt:2: parse: expected a non-negative integer, found 'four'");
    }
    SECTION("a negative number") {
        CHECK(hcbr::parse_cases("-3\n").error().code == Errc::parse);
    }
    SECTION("an explicit plus sign") {
        CHECK(hcbr::parse_cases("+3\n").error().code == Errc::parse);
    }
    SECTION("a number glued to something else") {
        CHECK(hcbr::parse_cases("12abc\n").error().code == Errc::parse);
        CHECK(hcbr::parse_cases("1:70.0\n").error().code == Errc::parse);
    }
    SECTION("a number that does not fit 32 bits") {
        const auto cases = hcbr::parse_cases("1\n4294967296\n");
        REQUIRE_FALSE(cases.has_value());
        CHECK(cases.error().code == Errc::out_of_range);
        CHECK(cases.error().line == 2U);
    }
}

TEST_CASE("the case policy decides what happens to ids that are not canonical", "[io]") {
    const std::string_view text = "1 2\n9 4 4\n";

    const auto strict = hcbr::parse_cases(text, hcbr::CasePolicy::strict);
    REQUIRE_FALSE(strict.has_value());
    CHECK(strict.error().code == Errc::invalid_case);
    CHECK(strict.error().line == 2U);

    const auto repaired = hcbr::parse_cases(text, hcbr::CasePolicy::repair);
    REQUIRE(repaired.has_value());
    CHECK(numbers(repaired->row(1)) == std::vector<std::uint32_t>{4, 9});
}

TEST_CASE("labels are 0/1 or -1/+1, one per line", "[io]") {
    using Labels = std::vector<Label>;
    const auto n = Label::negative;
    const auto p = Label::positive;
    CHECK(hcbr::parse_labels("0\n1\n1\n0\n").value() == Labels{n, p, p, n});
    CHECK(hcbr::parse_labels("-1\n+1\n1\n-1").value() == Labels{n, p, p, n});
    CHECK(hcbr::parse_labels(" 1 \r\n\t0\r\n").value() == Labels{p, n});
    CHECK(hcbr::parse_labels("").value().empty());
}

TEST_CASE("malformed labels are refused with their line number", "[io]") {
    SECTION("another number") {
        const auto labels = hcbr::parse_labels("0\n2\n", "y.txt");
        REQUIRE_FALSE(labels.has_value());
        CHECK(labels.error().code == Errc::invalid_label);
        CHECK(labels.error().line == 2U);
        CHECK(labels.error().source == "y.txt");
    }
    SECTION("an empty line") {
        CHECK(hcbr::parse_labels("0\n\n1\n").error().line == 2U);
    }
    SECTION("two labels on a line") {
        CHECK(hcbr::parse_labels("0 1\n").error().code == Errc::invalid_label);
    }
    SECTION("both spellings of the negative class") {
        const auto labels = hcbr::parse_labels("0\n1\n-1\n");
        REQUIRE_FALSE(labels.has_value());
        CHECK(labels.error().code == Errc::invalid_label);
        CHECK(labels.error().line == 3U);
        CHECK(labels.error().message.ends_with("line 1)"));
    }
}

TEST_CASE("a case set is loaded from a case file and a label file", "[io]") {
    const TempDir dir;
    const auto cases = dir.write("cases.txt", "1 2 3\n\n2 9\n");
    const auto labels = dir.write("labels.txt", "1\n0\n1\n");

    const auto set = hcbr::load_case_set(cases, labels);
    REQUIRE(set.has_value());
    CHECK(set->size() == 3U);
    CHECK(set->feature_bound() == 10U);
    CHECK(numbers(set->features(CaseId{2})) == std::vector<std::uint32_t>{2, 9});
    CHECK(set->label(CaseId{1}) == Label::negative);
}

TEST_CASE("loading reports which file is wrong", "[io]") {
    const TempDir dir;
    const auto cases = dir.write("cases.txt", "1 2\n3 x\n");
    const auto labels = dir.write("labels.txt", "1\n0\n");

    SECTION("a file that does not exist") {
        const auto missing = dir.path() / "nowhere.txt";
        const auto set = hcbr::load_case_set(missing, labels);
        REQUIRE_FALSE(set.has_value());
        CHECK(set.error().code == Errc::io);
        CHECK(set.error().source == missing.string());
    }
    SECTION("a malformed case file") {
        const auto set = hcbr::load_case_set(cases, labels);
        REQUIRE_FALSE(set.has_value());
        CHECK(set.error().code == Errc::parse);
        CHECK(set.error().source == cases.string());
        CHECK(set.error().line == 2U);
    }
    SECTION("files of different lengths") {
        const auto good_cases = dir.write("good.txt", "1 2\n3\n4\n");
        const auto set = hcbr::load_case_set(good_cases, labels);
        REQUIRE_FALSE(set.has_value());
        CHECK(set.error().code == Errc::size_mismatch);
    }
}

TEST_CASE("an empty file reads as empty text", "[io]") {
    const TempDir dir;
    const auto empty = dir.write("empty.txt", "");
    const auto text = hcbr::read_file(empty);
    REQUIRE(text.has_value());
    CHECK(text->empty());
}
