cmake_minimum_required(VERSION 3.26)
project(phoskintime_core LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module OPTIONAL_COMPONENTS Development.SABIModule)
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
# PKT_CARGO_PROFILE: release (wheels, timings) or fasttest (tools/dev_build.sh: no fat LTO); PKT_CARGO_FEATURES: the
# core's features for the static library ("jit" for release wheels; empty in test builds, which then compile no
# Cranelift).
set(PKT_CARGO_PROFILE "release" CACHE STRING "cargo profile of the static library")
set(PKT_CARGO_FEATURES "jit" CACHE STRING "cargo features of pkt-capi")
if(PKT_CARGO_FEATURES STREQUAL "")
  set(PKT_FEATURE_ARGS "")
else()
  set(PKT_FEATURE_ARGS --features "${PKT_CARGO_FEATURES}")
endif()
set(PKT_CAPI_LIB "${PKT_TARGET_DIR}/${PKT_CARGO_PROFILE}/${CMAKE_STATIC_LIBRARY_PREFIX}pkt_capi${CMAKE_STATIC_LIBRARY_SUFFIX}")
add_custom_target(pkt_capi_build
  # only the static library: with the rlib of the tests, cargo would not do the release profile's LTO
  COMMAND "${CARGO}" rustc --profile "${PKT_CARGO_PROFILE}" --crate-type staticlib --locked -p pkt-capi ${PKT_FEATURE_ARGS} --manifest-path "${PKT_ROOT}/Cargo.toml"
          --target-dir "${PKT_TARGET_DIR}"
  BYPRODUCTS "${PKT_CAPI_LIB}"
  USES_TERMINAL VERBATIM)

# abi3 on CPython 3.12+ (requires-python >= 3.12): one wheel per platform
nanobind_add_module(_core STABLE_ABI NB_STATIC
  src/module.cpp src/convert.cpp src/typed.cpp src/model.cpp src/problem.cpp src/functions.cpp src/report.cpp)
add_dependencies(_core pkt_capi_build)
target_include_directories(_core PRIVATE "${PKT_ROOT}/crates/pkt-capi/include")
target_link_libraries(_core PRIVATE "${PKT_CAPI_LIB}" Threads::Threads ${CMAKE_DL_LIBS})
if(UNIX)
  target_link_libraries(_core PRIVATE m)
endif()
if(WIN32)
  # the system libraries Rust's std links on Windows (`cargo rustc -- --print native-static-libs`)
  target_link_libraries(_core PRIVATE ntdll kernel32 advapi32 userenv ws2_32 bcrypt)
endif()

# the package: the pure-Python part (python/phoskintime_core) around the compiled module. Its _web files are symlinks
# into web/ and crates/pkt-wasm: each is installed as the file it points to (install(DIRECTORY) would keep the link).
set(PKT_PACKAGE "${PKT_ROOT}/python/phoskintime_core")
file(GLOB_RECURSE PKT_PACKAGE_FILES CONFIGURE_DEPENDS RELATIVE "${PKT_PACKAGE}" "${PKT_PACKAGE}/*")
foreach(file IN LISTS PKT_PACKAGE_FILES)
  if(file MATCHES "__pycache__|\\.(pyc|so)$")
    continue()
  endif()
  get_filename_component(real "${PKT_PACKAGE}/${file}" REALPATH)
  get_filename_component(dir "${file}" DIRECTORY)
  get_filename_component(name "${file}" NAME)
  install(FILES "${real}" DESTINATION "phoskintime_core/${dir}" RENAME "${name}")
endforeach()
install(TARGETS _core LIBRARY DESTINATION phoskintime_core)
