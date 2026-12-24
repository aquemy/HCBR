# The `hcbr._core` extension module. Built by scikit-build-core (`pip install .`), which provides
# nanobind and the Python to build against.
find_package(
  Python 3.12 REQUIRED
  COMPONENTS Interpreter Development.Module
  OPTIONAL_COMPONENTS Development.SABIModule
)
find_package(nanobind 3.1 CONFIG REQUIRED)

# STABLE_ABI: one binary serves every Python from 3.12 on.
nanobind_add_module(_core STABLE_ABI NB_STATIC src/core.cpp)
target_link_libraries(_core PRIVATE hcbr::hcbr)
hcbr_set_warnings(_core)

# nanobind's headers are third-party code: their warnings are not ours to fix. Its library target
# is created in this build, so it has to be marked as a system dependency by hand.
get_target_property(_core_libraries _core LINK_LIBRARIES)
foreach(library IN LISTS _core_libraries)
  if(TARGET ${library} AND library MATCHES "^nanobind")
    set_target_properties(${library} PROPERTIES SYSTEM ON)
  endif()
endforeach()

install(TARGETS _core LIBRARY DESTINATION hcbr)
