include(HcbrDependencies)
hcbr_fetch_cli11()

# Times each stage of the library on a dataset or on generated cases. Meaningful in an optimised
# build only: use the `release` preset.
add_executable(hcbr_bench bench.cpp)
target_link_libraries(hcbr_bench PRIVATE hcbr::hcbr CLI11::CLI11)
hcbr_set_warnings(hcbr_bench)

# The program is run once on small generated cases wherever the tests run, so that it keeps
# working. The timings of such a run mean nothing.
if(HCBR_BUILD_TESTS)
  add_test(NAME bench_table COMMAND hcbr_bench --generate table --rows 3000 --repeat 1)
  add_test(NAME bench_chain COMMAND hcbr_bench --generate chain --rows 500,1000 --repeat 1 --json)
endif()
