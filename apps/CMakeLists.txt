include(HcbrDependencies)
hcbr_fetch_cli11()

# The command as a library, so that the tests can run it in-process.
add_library(hcbr_cli STATIC cli.cpp)
target_include_directories(hcbr_cli PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(hcbr_cli PUBLIC hcbr::hcbr PRIVATE CLI11::CLI11)
hcbr_set_warnings(hcbr_cli)

add_executable(hcbr_app main.cpp)
set_target_properties(hcbr_app PROPERTIES OUTPUT_NAME hcbr)
target_link_libraries(hcbr_app PRIVATE hcbr_cli)
hcbr_set_warnings(hcbr_app)
