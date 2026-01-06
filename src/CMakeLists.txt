# CMakeLists.txt for Inferno LLM Inference Scheduler
#
# Build system for the distributed LLM inference scheduler
# with Inferno-style thread routing and custom scheduling

cmake_minimum_required(VERSION 3.16)
project(inferno-llm-scheduler VERSION 1.0.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ===========================================================================
# Options
# ===========================================================================

option(BUILD_SHARED_LIBS "Build shared libraries" ON)
option(BUILD_TESTS "Build test suite" ON)
option(BUILD_EXAMPLES "Build example applications" ON)
option(ENABLE_CUDA "Enable CUDA support for GPU inference" OFF)
option(ENABLE_ASIC "Enable ASIC worker support" ON)
option(ENABLE_TELEMETRY "Enable telemetry and monitoring" ON)
option(ENABLE_STYX "Enable Styx/9P protocol support" ON)

# ===========================================================================
# Dependencies
# ===========================================================================

find_package(Threads REQUIRED)

if(ENABLE_CUDA)
    find_package(CUDA REQUIRED)
    enable_language(CUDA)
endif()

# ===========================================================================
# Compiler Flags
# ===========================================================================

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
    add_compile_options(-march=native -mtune=native)
    
    if(CMAKE_BUILD_TYPE STREQUAL "Release")
        add_compile_options(-O3 -DNDEBUG)
    else()
        add_compile_options(-g -O0)
    endif()
endif()

# ===========================================================================
# Core Scheduler Library
# ===========================================================================

set(SCHEDULER_SOURCES
    inferno_llm_scheduler.cpp
)

set(SCHEDULER_HEADERS
    inferno_llm_scheduler.h
)

add_library(inferno_scheduler ${SCHEDULER_SOURCES})

target_include_directories(inferno_scheduler PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(inferno_scheduler PUBLIC
    Threads::Threads
)

if(ENABLE_CUDA)
    target_compile_definitions(inferno_scheduler PRIVATE INFERNO_ENABLE_CUDA=1)
    target_link_libraries(inferno_scheduler PRIVATE ${CUDA_LIBRARIES})
endif()

if(ENABLE_ASIC)
    target_compile_definitions(inferno_scheduler PRIVATE INFERNO_ENABLE_ASIC=1)
endif()

if(ENABLE_TELEMETRY)
    target_compile_definitions(inferno_scheduler PRIVATE INFERNO_ENABLE_TELEMETRY=1)
endif()

set_target_properties(inferno_scheduler PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 1
    PUBLIC_HEADER "${SCHEDULER_HEADERS}"
)

# ===========================================================================
# Styx/9P Protocol Library (Optional)
# ===========================================================================

if(ENABLE_STYX)
    set(STYX_SOURCES
        # styx/styx_client.cpp
        # styx/styx_server.cpp
    )
    
    # add_library(inferno_styx ${STYX_SOURCES})
    # target_link_libraries(inferno_styx PUBLIC inferno_scheduler)
endif()

# ===========================================================================
# Example Applications
# ===========================================================================

if(BUILD_EXAMPLES)
    # Simple inference server
    add_executable(inferno_server
        examples/server_main.cpp
    )
    target_link_libraries(inferno_server PRIVATE inferno_scheduler)
    
    # Benchmark tool
    add_executable(inferno_benchmark
        examples/benchmark_main.cpp
    )
    target_link_libraries(inferno_benchmark PRIVATE inferno_scheduler)
endif()

# ===========================================================================
# Tests
# ===========================================================================

if(BUILD_TESTS)
    enable_testing()
    
    add_executable(test_scheduler
        tests/test_scheduler.cpp
    )
    target_link_libraries(test_scheduler PRIVATE inferno_scheduler)
    add_test(NAME test_scheduler COMMAND test_scheduler)
    
    add_executable(test_batching
        tests/test_batching.cpp
    )
    target_link_libraries(test_batching PRIVATE inferno_scheduler)
    add_test(NAME test_batching COMMAND test_batching)
endif()

# ===========================================================================
# Installation
# ===========================================================================

include(GNUInstallDirs)

install(TARGETS inferno_scheduler
    EXPORT inferno-scheduler-targets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/inferno
)

install(EXPORT inferno-scheduler-targets
    FILE inferno-scheduler-targets.cmake
    NAMESPACE inferno::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/inferno-scheduler
)

# ===========================================================================
# Package Configuration
# ===========================================================================

include(CMakePackageConfigHelpers)

configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/inferno-scheduler-config.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/inferno-scheduler-config.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/inferno-scheduler
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/inferno-scheduler-config-version.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/inferno-scheduler-config.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/inferno-scheduler-config-version.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/inferno-scheduler
)

# ===========================================================================
# Summary
# ===========================================================================

message(STATUS "")
message(STATUS "Inferno LLM Scheduler Configuration:")
message(STATUS "  Version:          ${PROJECT_VERSION}")
message(STATUS "  CUDA Support:     ${ENABLE_CUDA}")
message(STATUS "  ASIC Support:     ${ENABLE_ASIC}")
message(STATUS "  Telemetry:        ${ENABLE_TELEMETRY}")
message(STATUS "  Styx/9P:          ${ENABLE_STYX}")
message(STATUS "  Build Tests:      ${BUILD_TESTS}")
message(STATUS "  Build Examples:   ${BUILD_EXAMPLES}")
message(STATUS "")
