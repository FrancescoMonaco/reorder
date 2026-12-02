cmake_minimum_required(VERSION 3.25)
Include(FetchContent)

project(REORDER CXX)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED On)
set(CMAKE_CXX_EXTENSIONS Off)
set(CMAKE_BUILD_PARALLEL_LEVEL 8)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Add warnings
add_compile_options(-Wall -Wextra -Wno-noexcept-type -Wno-implicit-fallthrough -Wno-unused-function)
# Always optimize as much as we can
# Instead of relying on -march=native (which breaks when building with nix) we
# define the flags we need here
add_compile_options(-O3 -g -march=native) #-mavx2 -mfma)

find_package(OpenMP)

# Prefer a system Icecream; otherwise use the vendored copy (works locally and
# on clusters with no package install).
find_package(icecream-cpp QUIET)
if(NOT icecream-cpp_FOUND)
  add_subdirectory(include/external/icecream-cpp)
  if(NOT TARGET icecream-cpp::icecream-cpp)
    add_library(icecream-cpp::icecream-cpp ALIAS icecream-cpp)
  endif()
endif()

include_directories("include")
include_directories("include/external/icecream-cpp")

add_executable(reorder test/reorder_test.cpp)
target_link_libraries(reorder PRIVATE icecream-cpp::icecream-cpp)
if (OpenMP_FOUND)
  target_link_libraries(reorder PRIVATE OpenMP::OpenMP_CXX)
endif()
# Lets the driver locate datasets/ regardless of launch directory.
target_compile_definitions(reorder PRIVATE "REORDER_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}\"")

add_executable(halo_smoke test/halo_smoke.cpp)
if (OpenMP_FOUND)
  target_link_libraries(halo_smoke PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(sweep4way test/sweep4way.cpp)
if (OpenMP_FOUND)
  target_link_libraries(sweep4way PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(halo_bench test/halo_bench.cpp)
if (OpenMP_FOUND)
  target_link_libraries(halo_bench PRIVATE OpenMP::OpenMP_CXX)
endif()


###############################################################################
# Python Bindings
#
# This cmake code is adapted from
# - https://nanobind.readthedocs.io/en/latest/building.html
# - https://nanobind.readthedocs.io/en/latest/packaging.html
# Explicitly find the Conda Python interpreter first if active
if(DEFINED ENV{CONDA_PREFIX})
  set(Python_EXECUTABLE "$ENV{CONDA_PREFIX}/bin/python")
endif()

find_package(Python 3.12
  REQUIRED COMPONENTS Interpreter Development.Module
  OPTIONAL_COMPONENTS Development.SABIModule)

# Prefer a pip/conda-installed nanobind (typical local env); otherwise fetch
# a known-good release (typical cluster modules without nanobind).
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT
  RESULT_VARIABLE nanobind_RESULT
  ERROR_QUIET)

if(nanobind_RESULT EQUAL 0 AND nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)
else()
  message(STATUS "nanobind not found via Python; fetching with FetchContent")
  FetchContent_Declare(
    nanobind
    GIT_REPOSITORY https://github.com/wjakob/nanobind.git
    GIT_TAG        v2.7.0
    GIT_SHALLOW    TRUE)
  FetchContent_MakeAvailable(nanobind)
endif()

nanobind_add_module(_reorder_impl NOMINSIZE NB_STATIC python/wrapper.cpp)
if (OpenMP_FOUND)
  target_link_libraries(_reorder_impl PRIVATE OpenMP::OpenMP_CXX)
endif()

# Place the compiled extension next to the Python entrypoint so
# `from CLUB._reorder_impl import ...` works after build.
set_target_properties(_reorder_impl PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/CLUB"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/CLUB" # For Windows DLLs/.pyd
)

install(TARGETS _reorder_impl LIBRARY DESTINATION reorder)

###############################################################################
# Clang-Format Integration
###############################################################################
find_program(CLANG_FORMAT_BIN NAMES clang-format)

if(CLANG_FORMAT_BIN)
    # Gather all C++ source and header files (excluding external libraries)
    file(GLOB_RECURSE SRC_FILES
        "include/club/*.hpp"
        "python/*.cpp"
        "test/*.cpp"
    )

    # Standalone (`--target format`); never a build dependency.
    add_custom_target(
        format
        COMMAND ${CLANG_FORMAT_BIN} -i ${SRC_FILES}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        COMMENT "Running clang-format on source files..."
    )
else()
    message(WARNING "clang-format not found. Auto-formatting is disabled.")
endif()
