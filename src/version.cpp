#include <hcbr/version.hpp>

#include <string_view>

namespace hcbr {

std::string_view library_version() noexcept {
    return HCBR_VERSION_STRING;
}

} // namespace hcbr
