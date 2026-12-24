include(HcbrDependencies)
hcbr_fetch_catch2()
include(Catch)

add_executable(
  hcbr_tests
  csr_test.cpp
  dataset_test.cpp
  decision_test.cpp
  error_test.cpp
  io_test.cpp
  metrics_test.cpp
  model_io_test.cpp
  model_test.cpp
  parallel_test.cpp
  partition_test.cpp
  projection_test.cpp
  random_test.cpp
  strength_test.cpp
  trainer_test.cpp
  types_test.cpp
  version_test.cpp
)
target_link_libraries(hcbr_tests PRIVATE hcbr::hcbr Catch2::Catch2WithMain)
hcbr_set_warnings(hcbr_tests)
hcbr_set_strict_floating_point(hcbr_tests)

# The command-line tests run the command in-process, so they exist only when it is built.
if(TARGET hcbr_cli)
  target_sources(hcbr_tests PRIVATE cli_test.cpp)
  target_link_libraries(hcbr_tests PRIVATE hcbr_cli)
endif()

# One CTest entry per TEST_CASE, so a failure names the case and `ctest -R` can select it.
catch_discover_tests(hcbr_tests)
