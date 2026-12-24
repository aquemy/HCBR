# Third-party code, fetched at a pinned release and checked against its SHA-256.
#
# To update one: change the version and the hash together. The hash is the output of
#   curl -sSL <url> | shasum -a 256
# A wrong hash stops the configure step; it is never skipped.
include(FetchContent)

# Honour a copy the user already has (a system package, a vendored tree) before downloading.
set(FETCHCONTENT_TRY_FIND_PACKAGE_MODE OPT_IN)

# A macro, not a function: Catch2 extends CMAKE_MODULE_PATH for the caller, and a function's scope
# would swallow that.
macro(hcbr_fetch_catch2)
  FetchContent_Declare(
    Catch2
    URL https://github.com/catchorg/Catch2/archive/refs/tags/v3.16.1.tar.gz
    URL_HASH SHA256=d16bd1b8b2364918bd472cb216394acb93bde6784890df0d91bccfb3f28d777d
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE
    SYSTEM
    FIND_PACKAGE_ARGS 3
  )
  FetchContent_MakeAvailable(Catch2)
  # Where Catch2's own CMake helpers live differs between a fetched tree and an installed package.
  if(DEFINED catch2_SOURCE_DIR AND EXISTS "${catch2_SOURCE_DIR}/extras")
    list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/extras")
  endif()
endmacro()

function(hcbr_fetch_cli11)
  FetchContent_Declare(
    CLI11
    URL https://github.com/CLIUtils/CLI11/archive/refs/tags/v2.7.2.tar.gz
    URL_HASH SHA256=46eef3101da70852ec7af026e09d485ccee81813331c8c6052d39344443b83da
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE
    SYSTEM
    FIND_PACKAGE_ARGS 2.4
  )
  FetchContent_MakeAvailable(CLI11)
endfunction()
