// Feeds arbitrary bytes to the text readers.
//
// The readers must never crash, and must keep their promises on whatever they accept: a case that
// was accepted is in canonical form, and a rejection always says why.

#include <hcbr/dataset.hpp>
#include <hcbr/io.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

// NOLINTNEXTLINE(readability-identifier-naming): the name libFuzzer looks for
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): bytes to characters
    const std::string_view text{reinterpret_cast<const char*>(data), size};

    for (const auto policy : {hcbr::CasePolicy::strict, hcbr::CasePolicy::repair}) {
        const auto cases = hcbr::parse_cases(text, policy);
        if (cases) {
            for (std::size_t i = 0; i < cases->rows(); ++i) {
                if (!hcbr::is_canonical(cases->row(i))) {
                    std::abort();
                }
            }
        } else if (cases.error().message.empty() || cases.error().line == 0) {
            std::abort();
        }
    }

    const auto labels = hcbr::parse_labels(text);
    if (!labels && (labels.error().message.empty() || labels.error().line == 0)) {
        std::abort();
    }
    return 0;
}
