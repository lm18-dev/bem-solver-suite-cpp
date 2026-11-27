cmake_minimum_required(VERSION 3.16)
project(MpiBemSolverCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Prefer a real system MPI installation (OpenMPI, MPICH, Intel MPI, or MS-MPI).
# If none is found locally, optionally fall back to the bundled multi-threaded
# in-process MPI-3 test shim so the exact <mpi.h> code can still be compiled and
# tested across multiple concurrent ranks without admin installation.
option(BEM_ALLOW_MPI_SHIM "Allow multi-threaded MPI-3 shim when no system MPI is installed" ON)
find_package(MPI QUIET)

set(BEM_MPI_SOURCES
    src/geometry.cpp
    src/quadrature.cpp
    src/symmetry.cpp
    src/kernels.cpp
    src/linear_algebra.cpp
    src/forcing.cpp
    src/solver.cpp
)

if (MPI_CXX_FOUND)
    message(STATUS "Found system MPI: ${MPI_CXX_LIBRARIES}")
    add_library(mpi_bem_core ${BEM_MPI_SOURCES})
    target_link_libraries(mpi_bem_core PUBLIC MPI::MPI_CXX)
elseif (BEM_ALLOW_MPI_SHIM)
    message(STATUS "No system MPI found -> using bundled multi-threaded MPI-3 shim for local build & testing.")
    add_library(mpi_bem_core ${BEM_MPI_SOURCES} third_party/mpi_thread_shim/mpi_thread_shim.cpp)
    target_include_directories(mpi_bem_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/third_party/mpi_thread_shim)
    target_compile_definitions(mpi_bem_core PUBLIC BEM_USING_MPI_THREAD_SHIM=1)
    find_package(Threads REQUIRED)
    target_link_libraries(mpi_bem_core PUBLIC Threads::Threads)
else()
    message(FATAL_ERROR "MPI not found. Install MS-MPI / OpenMPI / MPICH or set -DBEM_ALLOW_MPI_SHIM=ON.")
endif()

target_include_directories(mpi_bem_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if (MSVC)
    target_compile_options(mpi_bem_core PRIVATE /W4)
else()
    target_compile_options(mpi_bem_core PRIVATE -Wall -Wextra -Wpedantic -O2)
endif()

add_executable(mpi_bem_demo examples/main_demo.cpp)
target_link_libraries(mpi_bem_demo PRIVATE mpi_bem_core)

add_executable(mpi_bem_tests tests/test_mpi_bem.cpp)
target_link_libraries(mpi_bem_tests PRIVATE mpi_bem_core)

enable_testing()
if (MPI_CXX_FOUND AND MPIEXEC_EXECUTABLE)
    add_test(NAME MpiBemTestSuite_4Ranks
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 $<TARGET_FILE:mpi_bem_tests>)
else()
    add_test(NAME MpiBemTestSuite COMMAND mpi_bem_tests)
endif()
