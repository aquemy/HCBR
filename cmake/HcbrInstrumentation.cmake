# hcbr_enable_instrumentation()
#
# Applies HCBR_SANITIZE, HCBR_HARDENING, HCBR_COVERAGE and HCBR_BUILD_FUZZERS to every target
# declared after the call, fetched dependencies included. A sanitizer has to see both sides of every container it checks, and
# a hardened standard library must be the same one in every translation unit.
function(hcbr_enable_instrumentation)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    if(HCBR_SANITIZE OR HCBR_COVERAGE)
      message(FATAL_ERROR "HCBR_SANITIZE and HCBR_COVERAGE are supported with GCC and Clang only")
    endif()
    return()
  endif()

  if(HCBR_SANITIZE)
    set(known address undefined thread)
    foreach(sanitizer IN LISTS HCBR_SANITIZE)
      if(NOT sanitizer IN_LIST known)
        message(FATAL_ERROR "HCBR_SANITIZE: unknown sanitizer '${sanitizer}' (known: ${known})")
      endif()
    endforeach()
    if("thread" IN_LIST HCBR_SANITIZE AND "address" IN_LIST HCBR_SANITIZE)
      message(FATAL_ERROR "HCBR_SANITIZE: thread and address cannot be combined")
    endif()

    list(JOIN HCBR_SANITIZE "," joined)
    # A report must fail the test that produced it: without -fno-sanitize-recover, undefined
    # behaviour prints a line and the test still passes.
    add_compile_options(-fsanitize=${joined} -fno-sanitize-recover=all -fno-omit-frame-pointer)
    add_link_options(-fsanitize=${joined})
  endif()

  if(HCBR_BUILD_FUZZERS)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      message(FATAL_ERROR "HCBR_BUILD_FUZZERS needs Clang (libFuzzer)")
    endif()
    # Coverage feedback for libFuzzer in every translation unit; the fuzz targets themselves add
    # the driver with -fsanitize=fuzzer.
    add_compile_options(-fsanitize=fuzzer-no-link)
  endif()

  if(HCBR_HARDENING)
    # Each standard library reads its own macro and ignores the other one.
    add_compile_definitions(
      _GLIBCXX_ASSERTIONS _LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE
    )
  endif()

  if(HCBR_COVERAGE)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      add_compile_options(-fprofile-instr-generate -fcoverage-mapping)
      add_link_options(-fprofile-instr-generate)
    else()
      add_compile_options(--coverage)
      add_link_options(--coverage)
    endif()
  endif()
endfunction()
