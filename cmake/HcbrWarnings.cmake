# hcbr_set_warnings(<target>)
#
# Turns on a strict warning set, and clang-tidy when HCBR_CLANG_TIDY is set, for one of our own
# targets. Never call it on a dependency: their
# warnings are not ours to fix, and with HCBR_WARNINGS_AS_ERRORS they would break our build.
function(hcbr_set_warnings target)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    set(warnings /W4 /permissive-)
    if(HCBR_WARNINGS_AS_ERRORS)
      list(APPEND warnings /WX)
    endif()
  else()
    set(warnings
        -Wall
        -Wextra
        -Wpedantic
        -Wshadow
        -Wconversion
        -Wsign-conversion
        -Wold-style-cast
        -Wcast-align
        -Wnon-virtual-dtor
        -Woverloaded-virtual
        -Wnull-dereference
        -Wdouble-promotion
        -Wformat=2
        -Wimplicit-fallthrough
        -Wundef
        # Off on purpose. Option structs have a default for every field and are meant to be
        # initialised by naming only the fields that differ: fit(cases, {.seed = 7}). GCC and
        # Clang 19+ report each field left out of such an initialiser.
        -Wno-missing-field-initializers
    )
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      list(APPEND warnings -Wduplicated-cond -Wduplicated-branches -Wlogical-op -Wuseless-cast)
    endif()
    if(HCBR_WARNINGS_AS_ERRORS)
      list(APPEND warnings -Werror)
    endif()
  endif()
  target_compile_options(${target} PRIVATE ${warnings})

  # Static analysis is a property of our targets, never a global setting: a global
  # CMAKE_CXX_CLANG_TIDY would also analyse every fetched dependency.
  if(HCBR_CLANG_TIDY)
    set_target_properties(${target} PROPERTIES CXX_CLANG_TIDY "${HCBR_CLANG_TIDY}")
  endif()
endfunction()

# hcbr_set_strict_floating_point(<target>)
#
# Forbids fusing a multiplication and an addition into one rounded operation. Compilers do it by
# default where the processor has the instruction (arm64 always, x86-64 only with -march flags), so
# the same source would give strengths that differ in the last bit from one machine to the next,
# and a support that is 0 on one could be 1e-17 on another and change a decision. With this, the
# arithmetic is IEEE 754 operation by operation and a model is the same everywhere.
function(hcbr_set_strict_floating_point target)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    target_compile_options(${target} PRIVATE -ffp-contract=off)
  endif()
endfunction()
