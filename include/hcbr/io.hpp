#ifndef HCBR_IO_HPP
#define HCBR_IO_HPP

#include <hcbr/csr.hpp>
#include <hcbr/dataset.hpp>
#include <hcbr/error.hpp>
#include <hcbr/types.hpp>

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace hcbr {

// The text formats
// ----------------
// Cases:  one case per line; feature ids are non-negative integers separated by spaces or tabs.
//         An empty line is a case without features.
// Labels: one label per line; `0` or `-1` for the negative class, `1` or `+1` for the positive one.
//         A file uses one spelling of the negative class, not both.
// Lines end with LF or CRLF. A final line without a line ending counts.

/// Parses cases. Each one is brought to canonical form with `normalize_case(policy)`.
/// `source` only labels error messages.
[[nodiscard]] Result<Csr<FeatureId>> parse_cases(std::string_view text,
                                                 CasePolicy policy = CasePolicy::strict,
                                                 std::string_view source = {});

/// Parses labels. `source` only labels error messages.
[[nodiscard]] Result<std::vector<Label>> parse_labels(std::string_view text,
                                                      std::string_view source = {});

/// Reads a whole file into memory.
[[nodiscard]] Result<std::string> read_file(const std::filesystem::path& path);

/// Reads a case file and its label file, which must have the same number of lines.
[[nodiscard]] Result<CaseSet> load_case_set(const std::filesystem::path& cases_path,
                                            const std::filesystem::path& labels_path,
                                            CasePolicy policy = CasePolicy::strict);

} // namespace hcbr

#endif // HCBR_IO_HPP
