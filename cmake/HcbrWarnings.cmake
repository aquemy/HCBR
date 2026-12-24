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
