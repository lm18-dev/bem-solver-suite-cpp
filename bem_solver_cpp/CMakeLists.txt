cmake_minimum_required(VERSION 3.16)
project(BemSolverCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Core BEM static library
add_library(bem_core
    src/geometry.cpp
    src/quadrature.cpp
    src/symmetry.cpp
    src/kernels.cpp
    src/linear_algebra.cpp
    src/solver.cpp
)

target_include_directories(bem_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if (MSVC)
    target_compile_options(bem_core PRIVATE /W4)
else()
    target_compile_options(bem_core PRIVATE -Wall -Wextra -Wpedantic -O2)
endif()

# Walkthrough demo executable
add_executable(bem_demo examples/main_demo.cpp)
target_link_libraries(bem_demo PRIVATE bem_core)

# Comprehensive unit, convergence, and symmetry-equivalence test suite
add_executable(bem_tests tests/test_bem.cpp)
target_link_libraries(bem_tests PRIVATE bem_core)

enable_testing()
add_test(NAME BemTestSuite COMMAND bem_tests)
