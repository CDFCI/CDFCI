cmake_minimum_required(VERSION 3.20)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

project(
    CDFCI
    VERSION 1.3.0
    DESCRIPTION "Coordinate Descent Full Configuration Interaction"
    LANGUAGES CXX
)

include(CTest)
include(CheckIncludeFileCXX)
include(FetchContent)
include(GNUInstallDirs)

option(CDFCI_ENABLE_OPENMP "Build OpenMP-enabled executables when OpenMP is available" ON)
option(CDFCI_ENABLE_MPI "Build MPI-enabled CDFCI executables" OFF)
option(CDFCI_BUILD_PYTHON "Build the optional Python extension module" OFF)
option(CDFCI_BUILD_BENCHMARKS "Build energy-correction benchmark tools" OFF)
set(CDFCI_ARCH_FLAGS "" CACHE STRING "Additional architecture-specific compiler flags")

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# Prefer an existing Eigen installation.  A pinned release is downloaded when
# Eigen is not installed, so a submodule checkout is not required.
find_package(Eigen3 3.4 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/lib/eigen/Eigen/Core")
        message(STATUS "Using the vendored Eigen checkout")
        set(eigen_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/lib/eigen")
    else()
        message(STATUS "Eigen3 was not found; fetching Eigen 3.4.0")
        FetchContent_Declare(
            eigen
            URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
            URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
            # Eigen is header-only here.  Skipping its top-level CMake project
            # avoids importing Eigen's tests and install rules into this project.
            SOURCE_SUBDIR _cdfci_header_only
        )
        FetchContent_MakeAvailable(eigen)
    endif()
    add_library(Eigen3::Eigen INTERFACE IMPORTED GLOBAL)
    set_target_properties(
        Eigen3::Eigen
        PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${eigen_SOURCE_DIR}"
    )
endif()

add_library(cdfci_headers INTERFACE)
add_library(CDFCI::headers ALIAS cdfci_headers)
target_compile_features(cdfci_headers INTERFACE cxx_std_17)
target_include_directories(
    cdfci_headers
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
)
target_link_libraries(cdfci_headers INTERFACE Eigen3::Eigen)

# config.h selects __float128 for GCC when quadmath.h is available.  GCC ships
# the matching runtime, which must be linked by every executable/module.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    check_include_file_cxx(quadmath.h CDFCI_HAVE_QUADMATH_HEADER)
    if(CDFCI_HAVE_QUADMATH_HEADER)
        target_link_libraries(cdfci_headers INTERFACE quadmath)
    endif()
endif()

if(CDFCI_ARCH_FLAGS)
    separate_arguments(CDFCI_ARCH_FLAGS_LIST NATIVE_COMMAND "${CDFCI_ARCH_FLAGS}")
    target_compile_options(cdfci_headers INTERFACE ${CDFCI_ARCH_FLAGS_LIST})
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "Intel")
    target_compile_options(
        cdfci_headers
        INTERFACE
            -Wno-deprecated-builtins
            -Wno-tautological-constant-compare
    )
endif()

set(CDFCI_HAVE_OPENMP FALSE)
if(CDFCI_ENABLE_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        set(CDFCI_HAVE_OPENMP TRUE)
    else()
        message(WARNING "OpenMP was not found; OpenMP targets will not be built")
    endif()
endif()

function(cdfci_add_executable target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE CDFCI::headers)
endfunction()

function(cdfci_add_openmp_executable target source)
    if(CDFCI_HAVE_OPENMP)
        cdfci_add_executable(${target} ${source})
        target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
    endif()
endfunction()

cdfci_add_executable(cdfci src/main.cpp)
cdfci_add_executable(cdfci_tools src/tools.cpp)
cdfci_add_executable(optorbfci src/optorbfci.cpp)
cdfci_add_executable(xcdfci src/xcdfci.cpp)
cdfci_add_openmp_executable(cdfci_omp src/main.cpp)
cdfci_add_openmp_executable(xcdfci_omp src/xcdfci.cpp)

if(CDFCI_BUILD_BENCHMARKS)
    cdfci_add_executable(cdfci_energy_correction_benchmark test/benchmark_energy_correction.cpp)
    cdfci_add_openmp_executable(cdfci_energy_correction_benchmark_omp test/benchmark_energy_correction.cpp)
endif()

if(CDFCI_ENABLE_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
    cdfci_add_executable(cdfci_mpi src/main.cpp)
    target_compile_definitions(cdfci_mpi PRIVATE CDFCI_ENABLE_MPI)
    target_link_libraries(cdfci_mpi PRIVATE MPI::MPI_CXX)
    if(CDFCI_HAVE_OPENMP)
        target_link_libraries(cdfci_mpi PRIVATE OpenMP::OpenMP_CXX)
    endif()

    cdfci_add_executable(cdfci_mpi_serial src/main.cpp)
    target_compile_definitions(cdfci_mpi_serial PRIVATE CDFCI_ENABLE_MPI)
    target_link_libraries(cdfci_mpi_serial PRIVATE MPI::MPI_CXX)
endif()

set(CDFCI_INSTALL_TARGETS cdfci cdfci_tools optorbfci xcdfci)
if(CDFCI_ENABLE_MPI)
    list(APPEND CDFCI_INSTALL_TARGETS cdfci_mpi cdfci_mpi_serial)
endif()
if(CDFCI_HAVE_OPENMP)
    list(APPEND CDFCI_INSTALL_TARGETS cdfci_omp xcdfci_omp)
endif()
install(TARGETS ${CDFCI_INSTALL_TARGETS} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

if(CDFCI_BUILD_PYTHON)
    find_package(Python 3 REQUIRED COMPONENTS Interpreter Development.Module)
    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 2.11 QUIET CONFIG)
    if(NOT pybind11_FOUND)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/lib/pybind11/CMakeLists.txt")
            message(STATUS "Using the vendored pybind11 checkout")
            add_subdirectory(src/lib/pybind11 EXCLUDE_FROM_ALL)
        else()
            message(STATUS "pybind11 was not found; fetching pybind11 2.13.6")
            FetchContent_Declare(
                pybind11
                URL https://github.com/pybind/pybind11/archive/refs/tags/v2.13.6.tar.gz
            )
            FetchContent_MakeAvailable(pybind11)
        endif()
    endif()

    pybind11_add_module(cdfci_python MODULE src/pycdfci.cpp)
    set_target_properties(
        cdfci_python
        PROPERTIES
            OUTPUT_NAME _cdfci
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
    )
    target_link_libraries(cdfci_python PRIVATE CDFCI::headers)
    if(CDFCI_HAVE_OPENMP)
        target_link_libraries(cdfci_python PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

if(BUILD_TESTING)
    foreach(kind checkpoint energy_correction shifted_cache symmetry sector_solver wavefunction_move coordinate_updates)
        cdfci_add_executable(cdfci_${kind}_test test/test_${kind}.cpp)
        add_test(NAME cdfci.${kind} COMMAND cdfci_${kind}_test)
        set_tests_properties(cdfci.${kind} PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" TIMEOUT 300)
        if(CDFCI_HAVE_OPENMP)
            cdfci_add_openmp_executable(cdfci_${kind}_test_omp test/test_${kind}.cpp)
            add_test(NAME cdfci.${kind}_openmp COMMAND cdfci_${kind}_test_omp)
            set_tests_properties(cdfci.${kind}_openmp PROPERTIES
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
                ENVIRONMENT "OMP_NUM_THREADS=2;OMP_DYNAMIC=false" PROCESSORS 2 TIMEOUT 300)
        endif()
    endforeach()
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        if(TARGET cdfci_python)
            add_test(NAME cdfci.python_correction
                COMMAND "${Python_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/test/test_python_correction.py"
                    "$<TARGET_FILE_DIR:cdfci_python>"
                    "${CMAKE_CURRENT_SOURCE_DIR}/data/h2o_sto3g_psi4.FCIDUMP")
            set_tests_properties(cdfci.python_correction PROPERTIES
                ENVIRONMENT "OMP_NUM_THREADS=1;OMP_DYNAMIC=false" TIMEOUT 60)
        endif()
        if(TARGET cdfci_omp)
            add_test(NAME cdfci.compressed_restart
                COMMAND "${Python3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/test/test_compressed_restart.py"
                    "$<TARGET_FILE:cdfci>" "$<TARGET_FILE:cdfci_omp>"
                    "${CMAKE_CURRENT_SOURCE_DIR}/data/h2o_sto3g_psi4.FCIDUMP")
            set_tests_properties(cdfci.compressed_restart PROPERTIES
                ENVIRONMENT "OMP_NUM_THREADS=2;OMP_DYNAMIC=false" PROCESSORS 2 TIMEOUT 60)
        endif()
        foreach(frontend_target cdfci cdfci_omp)
            if(TARGET ${frontend_target})
                add_test(NAME ${frontend_target}.frontend_correction
                    COMMAND "${Python3_EXECUTABLE}"
                        "${CMAKE_CURRENT_SOURCE_DIR}/test/test_frontend_correction.py"
                        "$<TARGET_FILE:${frontend_target}>"
                        "${CMAKE_CURRENT_SOURCE_DIR}/data/h2o_sto3g_psi4.FCIDUMP")
                set_tests_properties(${frontend_target}.frontend_correction PROPERTIES
                    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_DYNAMIC=false" TIMEOUT 60)
            endif()
        endforeach()
        foreach(benchmark_target cdfci_energy_correction_benchmark cdfci_energy_correction_benchmark_omp)
            if(TARGET ${benchmark_target})
                set(benchmark_test_args)
                if(benchmark_target MATCHES "_omp$")
                    list(APPEND benchmark_test_args --smoke)
                endif()
                add_test(NAME ${benchmark_target}.output
                    COMMAND "${Python3_EXECUTABLE}"
                        "${CMAKE_CURRENT_SOURCE_DIR}/test/test_benchmark_output.py"
                        "$<TARGET_FILE:${benchmark_target}>"
                        "${CMAKE_CURRENT_SOURCE_DIR}/data/h2o_sto3g_psi4.FCIDUMP"
                        ${benchmark_test_args})
                set_tests_properties(${benchmark_target}.output PROPERTIES
                    ENVIRONMENT "OMP_NUM_THREADS=2;OMP_DYNAMIC=false" LABELS benchmark TIMEOUT 60)
                if(benchmark_target MATCHES "_omp$")
                    set_tests_properties(${benchmark_target}.output PROPERTIES PROCESSORS 2)
                endif()
            endif()
        endforeach()
    endif()

    cdfci_add_executable(cdfci_test_fcidump test/test_fcidump.cpp)
    add_test(NAME cdfci.integrals COMMAND "$<TARGET_FILE:cdfci_test_fcidump>")

    set(
        CDFCI_REGRESSION_TEST_CASES
        c2_ccpvdz_psi4
        cr2_ahlrichs_psi4
        h2o_ccpvdz_psi4
        h2o_ccpvdz_pyscf
        h2o_sto3g_psi4
        hubbard
        n2_ccpvdz_psi4
        n2_ccpvdz_psi4_eps1e-2
        n2_ccpvdz_psi4_triplet
        correction_pt2_scalar
        correction_olsen_scalar
        correction_olsen_block_compressed
        correction_h2o_sto3g_convergence
        correction_lih_sto3g_convergence
    )

    function(cdfci_add_regression_tests target variant)
        foreach(test_case IN LISTS CDFCI_REGRESSION_TEST_CASES)
            set(test_name "cdfci.${variant}.${test_case}")
            add_test(
                NAME "${test_name}"
                COMMAND "$<TARGET_FILE:${target}>" -D "--test-case=${test_case}"
            )
            set_tests_properties(
                "${test_name}"
                PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/test"
            )
            if(ARGC GREATER 2)
                set_tests_properties("${test_name}" PROPERTIES ENVIRONMENT "${ARGV2}")
            endif()
            if(variant STREQUAL "openmp")
                set_tests_properties("${test_name}" PROPERTIES PROCESSORS 2)
            endif()
            if(NOT test_case MATCHES "^correction_")
                set_tests_properties("${test_name}" PROPERTIES LABELS molecular_regression)
            endif()
            if(test_case MATCHES "^correction_")
                # Golden trajectories use one thread for both container types;
                # separate correction unit tests exercise two-thread updates.
                set_tests_properties("${test_name}" PROPERTIES
                    ENVIRONMENT "OMP_NUM_THREADS=1;OMP_DYNAMIC=FALSE"
                    LABELS "numerical_regression" PROCESSORS 1 TIMEOUT 60)
            endif()
            if(test_case MATCHES "_convergence$")
                set_tests_properties("${test_name}" PROPERTIES
                    LABELS "numerical_regression;convergence")
            endif()
        endforeach()
    endfunction()

    cdfci_add_executable(cdfci_test test/test_system.cpp)
    add_test(NAME cdfci.storage_capacity COMMAND cdfci_test -D --test-case=storage_capacity)
    set_tests_properties(cdfci.storage_capacity PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/test")
    cdfci_add_regression_tests(cdfci_test serial)

    if(CDFCI_HAVE_OPENMP)
        cdfci_add_openmp_executable(cdfci_test_fcidump_omp test/test_fcidump.cpp)
        add_test(NAME cdfci.integrals.openmp COMMAND "$<TARGET_FILE:cdfci_test_fcidump_omp>")
        set_tests_properties(
            cdfci.integrals.openmp
            PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4;OMP_DYNAMIC=FALSE" PROCESSORS 4
        )

        cdfci_add_openmp_executable(cdfci_test_omp test/test_system.cpp)
        cdfci_add_regression_tests(cdfci_test_omp openmp "OMP_NUM_THREADS=2")
    endif()

    if(CDFCI_ENABLE_MPI)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        set(CDFCI_MPI_TEST_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/test/mpi_regression.py")
        set(CDFCI_MPI_TEST_INPUT
            "${CMAKE_CURRENT_SOURCE_DIR}/regression_tests/h2o/sto3g_psi4/input.json")
        set(CDFCI_MPI_TEST_LAUNCHER_ARGS "")
        foreach(flag IN LISTS MPIEXEC_PREFLAGS)
            list(APPEND CDFCI_MPI_TEST_LAUNCHER_ARGS "--launcher-arg=${flag}")
        endforeach()

        cdfci_add_executable(cdfci_mpi_result_test test/test_mpi_result.cpp)
        target_compile_definitions(cdfci_mpi_result_test PRIVATE CDFCI_ENABLE_MPI)
        target_link_libraries(cdfci_mpi_result_test PRIVATE MPI::MPI_CXX)
        if(CDFCI_HAVE_OPENMP)
            target_link_libraries(cdfci_mpi_result_test PRIVATE OpenMP::OpenMP_CXX)
        endif()
        foreach(ranks 1 2)
            add_test(NAME cdfci.mpi.result_metadata_${ranks}_rank
                COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "${ranks}"
                    ${MPIEXEC_PREFLAGS} "$<TARGET_FILE:cdfci_mpi_result_test>"
                    ${MPIEXEC_POSTFLAGS} "${CMAKE_CURRENT_SOURCE_DIR}/data/h2o_sto3g_psi4.FCIDUMP")
            set_tests_properties(cdfci.mpi.result_metadata_${ranks}_rank PROPERTIES
                LABELS mpi PROCESSORS "${ranks}" RUN_SERIAL TRUE TIMEOUT 100
                ENVIRONMENT "OMP_NUM_THREADS=2;OMP_DYNAMIC=false")
        endforeach()

        function(cdfci_add_mpi_regression_test name target ranks coordinates)
            add_test(
                NAME "cdfci.mpi.${name}"
                COMMAND "${Python3_EXECUTABLE}" "${CDFCI_MPI_TEST_SCRIPT}"
                    --mpi-executable "$<TARGET_FILE:${target}>"
                    --mpi-launcher "${MPIEXEC_EXECUTABLE}"
                    "--numproc-flag=${MPIEXEC_NUMPROC_FLAG}"
                    ${CDFCI_MPI_TEST_LAUNCHER_ARGS}
                    --input "${CDFCI_MPI_TEST_INPUT}"
                    --temp-root "${CMAKE_BINARY_DIR}"
                    --ranks "${ranks}"
                    --coordinates "${coordinates}"
                    ${ARGN}
            )
            set_tests_properties("cdfci.mpi.${name}" PROPERTIES
                LABELS mpi
                PROCESSORS "${ranks}"
                RUN_SERIAL TRUE
                TIMEOUT 100)
        endfunction()

        cdfci_add_mpi_regression_test(single_rank cdfci_mpi_serial 1 1
            --serial-executable "$<TARGET_FILE:cdfci>" --compare-serial --tolerance 1e-10)
        # Short fixed-iteration energies from H2O/STO-3G on the MPI baseline.
        # The tolerance allows small differences between MPI implementations.
        cdfci_add_mpi_regression_test(two_rank_scalar cdfci_mpi_serial 2 1
            --expected-energy -75.714718155754 --tolerance 1e-5)
        cdfci_add_mpi_regression_test(two_rank_block cdfci_mpi_serial 2 4
            --expected-energy -75.715982300658 --tolerance 1e-5)
        cdfci_add_mpi_regression_test(four_rank_block cdfci_mpi_serial 4 4
            --expected-energy -75.715982300658 --tolerance 1e-5)
        if(CDFCI_HAVE_OPENMP)
            cdfci_add_mpi_regression_test(two_rank_hybrid cdfci_mpi 2 4 --threads 2
                --expected-energy -75.715982300658 --tolerance 1e-5)
            set_tests_properties(cdfci.mpi.two_rank_hybrid PROPERTIES SKIP_RETURN_CODE 77)
        endif()
        cdfci_add_mpi_regression_test(single_rank_threshold cdfci_mpi_serial 1 1
            --z-threshold 1e-3 --compare-zero-threshold
            --serial-executable "$<TARGET_FILE:cdfci>" --compare-serial --tolerance 1e-10)
        cdfci_add_mpi_regression_test(two_rank_scalar_threshold cdfci_mpi_serial 2 1
            --z-threshold 1e-3 --compare-zero-threshold)
        cdfci_add_mpi_regression_test(two_rank_block_threshold cdfci_mpi_serial 2 4
            --z-threshold 1e-3 --compare-zero-threshold)
        cdfci_add_mpi_regression_test(four_rank_block_threshold cdfci_mpi_serial 4 4
            --z-threshold 1e-3 --compare-zero-threshold)
        cdfci_add_mpi_regression_test(two_rank_threshold_correction cdfci_mpi_serial 2 4
            --z-threshold 1e-3 --compare-zero-threshold --energy-correction)
        if(CDFCI_HAVE_OPENMP)
            cdfci_add_mpi_regression_test(two_rank_hybrid_threshold cdfci_mpi 2 4
                --z-threshold 1e-3 --compare-zero-threshold --threads 2)
            set_tests_properties(cdfci.mpi.two_rank_hybrid_threshold PROPERTIES SKIP_RETURN_CODE 77)
        endif()
        cdfci_add_mpi_regression_test(invalid_block_size cdfci_mpi_serial 2 0
            --expect-error "num_coordinates should be at least 1")
        cdfci_add_mpi_regression_test(single_rank_correction cdfci_mpi_serial 1 1
            --energy-correction --serial-executable "$<TARGET_FILE:cdfci>" --compare-serial --tolerance 1e-10)
        cdfci_add_mpi_regression_test(two_rank_correction cdfci_mpi_serial 2 1
            --energy-correction --iterations 100)
        cdfci_add_mpi_regression_test(two_rank_partial_report cdfci_mpi_serial 2 4
            --iterations 105 --report-interval 10)
        cdfci_add_mpi_regression_test(two_rank_partial_report_correction cdfci_mpi_serial 2 1
            --energy-correction --iterations 105 --report-interval 10)
        cdfci_add_mpi_regression_test(four_rank_correction cdfci_mpi_serial 4 4
            --energy-correction --iterations 100)
        if(CDFCI_HAVE_OPENMP)
            cdfci_add_mpi_regression_test(two_rank_hybrid_correction cdfci_mpi 2 4
                --energy-correction --threads 2 --iterations 100)
            cdfci_add_mpi_regression_test(two_rank_hybrid_partial_report_correction cdfci_mpi 2 4
                --energy-correction --threads 2 --iterations 105 --report-interval 10)
            set_tests_properties(cdfci.mpi.two_rank_hybrid_correction
                cdfci.mpi.two_rank_hybrid_partial_report_correction PROPERTIES SKIP_RETURN_CODE 77)
        endif()
    endif()
endif()

if(UNIX AND CDFCI_HAVE_OPENMP)
    find_program(BASH_EXECUTABLE bash REQUIRED)
    add_custom_target(
        examples
        COMMAND
            "${CMAKE_COMMAND}" -E env
            "CDFCI_BIN_DIR=$<TARGET_FILE_DIR:cdfci>"
            "${BASH_EXECUTABLE}" ./run_all.sh
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/examples"
        DEPENDS cdfci cdfci_omp cdfci_tools optorbfci xcdfci
        USES_TERMINAL
        COMMENT "Running CDFCI examples"
    )
endif()
