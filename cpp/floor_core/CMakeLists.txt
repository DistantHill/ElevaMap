# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Copyright (c) 2026 DistantHill

cmake_minimum_required(VERSION 3.16)
project(floor_core VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(floor_core INTERFACE)
target_include_directories(floor_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(floor_core INTERFACE cxx_std_20)

option(FLOOR_CORE_BUILD_TESTS "Build unit tests and parity runner" ON)
set(FLOOR_REASONER_ROOT "" CACHE PATH "Optional repo root containing floor_reasoner/ for parity CTest")

if(FLOOR_CORE_BUILD_TESTS)
    include(CTest)
    enable_testing()

    add_executable(test_floor_core tests/test_floor_core.cpp)
    target_link_libraries(test_floor_core PRIVATE floor_core)
    target_compile_options(test_floor_core PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME floor_core_unit COMMAND test_floor_core)

    add_executable(floor_core_parity_cli src/floor_core_parity_cli.cpp)
    target_link_libraries(floor_core_parity_cli PRIVATE floor_core)
    target_compile_options(floor_core_parity_cli PRIVATE -Wall -Wextra -Wpedantic)

    set(_candidate_root "${FLOOR_REASONER_ROOT}")
    if(_candidate_root STREQUAL "")
        get_filename_component(_candidate_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
    endif()
    if(EXISTS "${_candidate_root}/floor_reasoner/sprt_floor_reasoner.py")
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_FOUND)
            add_test(
                NAME floor_core_parity_golden
                COMMAND ${Python3_EXECUTABLE}
                    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_parity_golden.py"
                    --cli $<TARGET_FILE:floor_core_parity_cli>
                    --floor-reasoner-root "${_candidate_root}"
                    --tol 1e-6
            )
        endif()
    endif()
endif()
