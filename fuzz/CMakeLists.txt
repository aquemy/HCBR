# One executable per entry point that takes untrusted bytes.
#   build/fuzz/fuzz/parse_fuzz fuzz/corpus/parse -max_total_time=60
#   build/fuzz/fuzz/model_fuzz fuzz/corpus/model -max_total_time=60
function(hcbr_add_fuzzer name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE hcbr::hcbr)
  target_compile_options(${name} PRIVATE -fsanitize=fuzzer)
  target_link_options(${name} PRIVATE -fsanitize=fuzzer)
  hcbr_set_warnings(${name})
endfunction()

hcbr_add_fuzzer(parse_fuzz)
hcbr_add_fuzzer(model_fuzz)
