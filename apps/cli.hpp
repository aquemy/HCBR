#ifndef HCBR_APPS_CLI_HPP
#define HCBR_APPS_CLI_HPP

#include <iosfwd>
#include <span>
#include <string>

namespace hcbr::cli {

/// Exit codes of the `hcbr` command.
inline constexpr int exit_ok = 0;
inline constexpr int exit_failure = 1; ///< the command was understood and could not be carried out
inline constexpr int exit_usage = 2;   ///< the command line itself is wrong

/// Runs the `hcbr` command on its arguments (without the program name). Results go to `out`,
/// diagnostics to `err`; nothing else is written anywhere except the files the arguments name.
int run(std::span<const std::string> arguments, std::ostream& out, std::ostream& err);

} // namespace hcbr::cli

#endif // HCBR_APPS_CLI_HPP
