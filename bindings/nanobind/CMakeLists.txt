cmake_minimum_required(VERSION 3.26)
project(phoskintime_core_nb LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module OPTIONAL_COMPONENTS Development.SABIModule)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)
find_package(Threads REQUIRED)

# the Rust static library, built by cargo (which decides itself what is out of date)
get_filename_component(PKT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
if(DEFINED ENV{CARGO_TARGET_DIR})
  set(PKT_TARGET_DIR "$ENV{CARGO_TARGET_DIR}")
else()
  set(PKT_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/cargo")
endif()
find_program(CARGO cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
set(PKT_CAPI_LIB "${PKT_TARGET_DIR}/release/${CMAKE_STATIC_LIBRARY_PREFIX}pkt_capi${CMAKE_STATIC_LIBRARY_SUFFIX}")
add_custom_target(pkt_capi_build
  COMMAND "${CARGO}" build --release --locked -p pkt-capi --features jit --manifest-path "${PKT_ROOT}/Cargo.toml"
          --target-dir "${PKT_TARGET_DIR}"
  BYPRODUCTS "${PKT_CAPI_LIB}"
  USES_TERMINAL VERBATIM)

# abi3 on CPython 3.12+ (ignored by nanobind below that)
nanobind_add_module(phoskintime_core_nb STABLE_ABI NB_STATIC src/module.cpp)
add_dependencies(phoskintime_core_nb pkt_capi_build)
target_include_directories(phoskintime_core_nb PRIVATE "${PKT_ROOT}/crates/pkt-capi/include")
target_link_libraries(phoskintime_core_nb PRIVATE "${PKT_CAPI_LIB}" Threads::Threads ${CMAKE_DL_LIBS})
if(UNIX)
  target_link_libraries(phoskintime_core_nb PRIVATE m)
endif()

install(TARGETS phoskintime_core_nb LIBRARY DESTINATION .)
