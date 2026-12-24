#include "cli.hpp"

#include <exception>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    try {
        const std::vector<std::string> arguments(argv + (argc > 0 ? 1 : 0), argv + argc);
        return hcbr::cli::run(arguments, std::cout, std::cerr);
    } catch (const std::exception& error) {
        // Reached only when memory runs out or a stream throws: the library reports bad input by
        // value.
        std::cerr << "hcbr: " << error.what() << '\n';
        return hcbr::cli::exit_failure;
    }
}
