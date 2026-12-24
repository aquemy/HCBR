cmake_minimum_required(VERSION 3.25)

# Name a library once on a link line even when two dependencies bring it in (CMake 3.29+); Apple's
# linker warns otherwise.
if(POLICY CMP0156)
  cmake_policy(SET CMP0156 NEW)
endif()

project(
  hcbr
  VERSION 0.2.0
  DESCRIPTION "Hypergraph Case-Based Reasoning"
  HOMEPAGE_URL "https://github.com/aquemy/HCBR"
  LANGUAGES CXX
)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

option(HCBR_BUILD_TESTS "Build the test suite" ${PROJECT_IS_TOP_LEVEL})
option(HCBR_BUILD_CLI "Build the hcbr command" ${PROJECT_IS_TOP_LEVEL})
option(HCBR_BUILD_BENCHMARKS "Build the benchmark program" OFF)
option(HCBR_BUILD_PYTHON "Build the Python extension module (normally through pip)" OFF)
option(HCBR_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(HCBR_HARDENING "Enable the standard library's bounds and precondition checks" OFF)
option(HCBR_COVERAGE "Instrument the build for coverage" OFF)
option(HCBR_BUILD_FUZZERS "Build the libFuzzer targets (Clang only)" OFF)
set(HCBR_SANITIZE "" CACHE STRING "Sanitizers to enable, as a list: address;undefined or thread")
set(HCBR_CLANG_TIDY "" CACHE STRING "clang-tidy command line to run on our targets (empty: off)")

if(PROJECT_IS_TOP_LEVEL)
  # One language standard for the whole build. Dependencies do not link to hcbr, so the PUBLIC
  # cxx_std_23 below never reaches them, and a test framework built as C++14 lacks the
  # std::string_view support that C++23 tests call into.
  set(CMAKE_CXX_STANDARD 23)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
endif()

include(HcbrWarnings)
include(HcbrInstrumentation)

# Sanitizers, hardening and coverage change the code every translation unit emits, so they apply to
# the whole build, dependencies included. Warnings apply to our own targets only.
hcbr_enable_instrumentation()

# The version is written once, in project() above, and generated into a header from there.
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/include/hcbr/version.hpp.in"
  "${CMAKE_CURRENT_BINARY_DIR}/generated/hcbr/version.hpp"
  @ONLY
)

add_library(
  hcbr
  src/dataset.cpp
  src/decision.cpp
  src/error.cpp
  src/io.cpp
  src/metrics.cpp
  src/model.cpp
  src/model_io.cpp
  src/partition.cpp
  src/projection.cpp
  src/strength.cpp
  src/trainer.cpp
  src/version.cpp
)
add_library(hcbr::hcbr ALIAS hcbr)
target_compile_features(hcbr PUBLIC cxx_std_23)
# The batch functions run on std::thread.
find_package(Threads REQUIRED)
target_link_libraries(hcbr PUBLIC Threads::Threads)
target_include_directories(
  hcbr
  PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
         "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>"
         "$<INSTALL_INTERFACE:include>"
)
hcbr_set_warnings(hcbr)
hcbr_set_strict_floating_point(hcbr)

if(HCBR_BUILD_CLI)
  add_subdirectory(apps)
endif()

if(HCBR_BUILD_PYTHON)
  # The extension is a shared object, so the library it links must be position-independent.
  set_target_properties(hcbr PROPERTIES POSITION_INDEPENDENT_CODE ON)
  add_subdirectory(python)
endif()

if(HCBR_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(HCBR_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()

if(HCBR_BUILD_FUZZERS)
  add_subdirectory(fuzz)
endif()
