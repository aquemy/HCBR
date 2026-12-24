#ifndef HCBR_TESTS_TEMP_DIR_HPP
#define HCBR_TESTS_TEMP_DIR_HPP

#include <filesystem>
#include <fstream>
#include <ios>
#include <random>
#include <string>
#include <string_view>
#include <system_error>

namespace hcbr::test {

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

} // namespace hcbr::test

#endif // HCBR_TESTS_TEMP_DIR_HPP
