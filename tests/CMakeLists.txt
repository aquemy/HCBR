include(HcbrDependencies)
hcbr_fetch_catch2()
include(Catch)

add_executable(
  hcbr_tests
  csr_test.cpp
  dataset_test.cpp
  error_test.cpp
  io_test.cpp
  partition_test.cpp
  types_test.cpp
  version_test.cpp
)
target_link_libraries(hcbr_tests PRIVATE hcbr::hcbr Catch2::Catch2WithMain)
hcbr_set_warnings(hcbr_tests)

# One CTest entry per TEST_CASE, so a failure names the case and `ctest -R` can select it.
catch_discover_tests(hcbr_tests)
