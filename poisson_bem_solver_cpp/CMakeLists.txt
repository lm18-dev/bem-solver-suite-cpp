cmake_minimum_required(VERSION 3.16)
project(PoissonBemSolverCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Core 2D Laplace & Poisson BEM static library
add_library(poisson_bem_core
    src/geometry.cpp
    src/quadrature.cpp
    src/symmetry.cpp
    src/kernels.cpp
    src/linear_algebra.cpp
    src/forcing.cpp
    src/solver.cpp
)

target_include_directories(poisson_bem_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if (MSVC)
    target_compile_options(poisson_bem_core PRIVATE /W4)
else()
    target_compile_options(poisson_bem_core PRIVATE -Wall -Wextra -Wpedantic -O2)
endif()

# Walkthrough demo executable (Exact Harmonic Poisson + General Non-Harmonic Poisson)
add_executable(poisson_bem_demo examples/main_demo.cpp)
target_link_libraries(poisson_bem_demo PRIVATE poisson_bem_core)

# Comprehensive unit, convergence, symmetry, and Poisson forcing test suite
add_executable(poisson_bem_tests tests/test_poisson_bem.cpp)
target_link_libraries(poisson_bem_tests PRIVATE poisson_bem_core)

enable_testing()
add_test(NAME PoissonBemTestSuite COMMAND poisson_bem_tests)
