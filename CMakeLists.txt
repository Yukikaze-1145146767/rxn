cmake_minimum_required(VERSION 3.16)
project(rxn VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

add_library(rxn STATIC
    src/workspace.cpp
    src/executor.cpp
    src/kernels_ai.cpp
    src/kernels_render.cpp
    src/rxn_c_api.cpp)
target_include_directories(rxn PUBLIC include)
target_compile_features(rxn PUBLIC cxx_std_17)
target_link_libraries(rxn PUBLIC Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(rxn PRIVATE -O2 -Wall -Wextra -Wpedantic -ffp-contract=off)
endif()

option(RXN_ENABLE_AVX2 "Allow runtime-dispatched AVX2 kernels on x86" ON)
if(NOT RXN_ENABLE_AVX2)
    target_compile_definitions(rxn PRIVATE RXN_DISABLE_AVX2)
endif()

option(RXN_BUILD_BENCH "Build the standalone latency benchmark" OFF)
if(RXN_BUILD_BENCH)
    add_executable(rxn_bench bench/bench.cpp)
    target_link_libraries(rxn_bench PRIVATE rxn)
    add_executable(rxn_dispatch bench/dispatch.cpp)
    target_include_directories(rxn_dispatch PRIVATE src)
    target_link_libraries(rxn_dispatch PRIVATE rxn)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(rxn_tests tests/runtime.cpp)
    target_link_libraries(rxn_tests PRIVATE rxn)
    add_test(NAME runtime COMMAND rxn_tests)
    add_executable(rxn_c11 tests/c11.c)
    target_link_libraries(rxn_c11 PRIVATE rxn)
    add_test(NAME c11 COMMAND rxn_c11)
endif()
