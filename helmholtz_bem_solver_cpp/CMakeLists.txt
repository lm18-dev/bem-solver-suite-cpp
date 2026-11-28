cmake_minimum_required(VERSION 3.16)
project(HelmholtzBemSolverCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Core 2D Inhomogeneous Helmholtz BEM static library
add_library(helmholtz_bem_core
    src/geometry.cpp
    src/quadrature.cpp
    src/symmetry.cpp
    src/bessel.cpp
    src/kernels.cpp
    src/linear_algebra.cpp
    src/forcing.cpp
    src/solver.cpp
)

target_include_directories(helmholtz_bem_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if (MSVC)
    target_compile_options(helmholtz_bem_core PRIVATE /W4)
else()
    target_compile_options(helmholtz_bem_core PRIVATE -Wall -Wextra -Wpedantic -O2)
endif()

# Walkthrough demo executable (D3 resonant, D6 general inhomogeneous, modified & damped Robin)
add_executable(helmholtz_bem_demo examples/main_demo.cpp)
target_link_libraries(helmholtz_bem_demo PRIVATE helmholtz_bem_core)

# Half-plane Robin Laplacian & Impedance Helmholtz theoretical verification experiment
add_executable(halfplane_robin_experiment examples/halfplane_robin_experiment.cpp)
target_link_libraries(halfplane_robin_experiment PRIVATE helmholtz_bem_core)

# Comprehensive verification test suite
add_executable(helmholtz_bem_tests tests/test_helmholtz_bem.cpp)
target_link_libraries(helmholtz_bem_tests PRIVATE helmholtz_bem_core)

# Curved-boundary Robin Laplacian & curvature-shifted spectrum tests
add_executable(test_curved_robin_bem tests/test_curved_robin_bem.cpp)
target_link_libraries(test_curved_robin_bem PRIVATE helmholtz_bem_core)

# Spatially periodic Robin BC (coupled Fourier-Bessel & homogenization) tests
add_executable(test_periodic_robin_bem tests/test_periodic_robin_bem.cpp)
target_link_libraries(test_periodic_robin_bem PRIVATE helmholtz_bem_core)

# 1. Polygons & corner-bound Robin states (Square D_4 & Equilateral Triangle D_3)
add_executable(test_polygon_robin_bem tests/test_polygon_robin_bem.cpp)
target_link_libraries(test_polygon_robin_bem PRIVATE helmholtz_bem_core)

# 2. Curved Ellipse & two-well curvature tunneling doublet (D_2)
add_executable(test_ellipse_tunneling_bem tests/test_ellipse_tunneling_bem.cpp)
target_link_libraries(test_ellipse_tunneling_bem PRIVATE helmholtz_bem_core)

# 3. PT-symmetric non-self-adjoint & sign-changing Robin cavity (C_s)
add_executable(test_pt_symmetric_robin_bem tests/test_pt_symmetric_robin_bem.cpp)
target_link_libraries(test_pt_symmetric_robin_bem PRIVATE helmholtz_bem_core)

# 4. Alternating mixed Dirichlet-Robin / Zaremba strange-term homogenization (D_n)
add_executable(test_zaremba_homogenization_bem tests/test_zaremba_homogenization_bem.cpp)
target_link_libraries(test_zaremba_homogenization_bem PRIVATE helmholtz_bem_core)

# 5. Concentric Annulus & Freitas-Krejcirik disproof of Bareket's conjecture (D_n)
add_executable(test_annulus_bareket_bem tests/test_annulus_bareket_bem.cpp)
target_link_libraries(test_annulus_bareket_bem PRIVATE helmholtz_bem_core)

# 6. Impedance-damped Whispering-Gallery resonances & Q-factors (D_n)
add_executable(test_whispering_gallery_bem tests/test_whispering_gallery_bem.cpp)
target_link_libraries(test_whispering_gallery_bem PRIVATE helmholtz_bem_core)

enable_testing()
add_test(NAME HelmholtzBemTestSuite COMMAND helmholtz_bem_tests)
add_test(NAME HalfPlaneRobinExperiment COMMAND halfplane_robin_experiment)
add_test(NAME CurvedRobinBemTests COMMAND test_curved_robin_bem)
add_test(NAME PeriodicRobinBemTests COMMAND test_periodic_robin_bem)
add_test(NAME PolygonRobinBemTests COMMAND test_polygon_robin_bem)
add_test(NAME EllipseTunnelingBemTests COMMAND test_ellipse_tunneling_bem)
add_test(NAME PTSymmetricRobinBemTests COMMAND test_pt_symmetric_robin_bem)
add_test(NAME ZarembaHomogenizationBemTests COMMAND test_zaremba_homogenization_bem)
add_test(NAME AnnulusBareketBemTests COMMAND test_annulus_bareket_bem)
add_test(NAME WhisperingGalleryBemTests COMMAND test_whispering_gallery_bem)
