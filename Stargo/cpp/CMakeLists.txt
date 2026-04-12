# MIT License
# Copyright (c) 2026 GoAI Project

cmake_minimum_required(VERSION 3.10)
project(go_ai_backend 
    VERSION 1.0.0
    DESCRIPTION "Go AI Backend - Cross-platform C++ Library"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(WIN32)
    message(STATUS "Building for Windows")
    add_definitions(-DPLATFORM_WINDOWS)
    set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
elseif(APPLE)
    message(STATUS "Building for macOS")
    add_definitions(-DPLATFORM_MACOS)
elseif(UNIX AND NOT APPLE)
    message(STATUS "Building for Linux/Unix")
    add_definitions(-DPLATFORM_LINUX)
endif()

if(MSVC)
    add_compile_options(/W4 /O2)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
else()
    add_compile_options(-Wall -Wextra -O2)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        add_compile_options(-Wno-unused-parameter)
    endif()
endif()

include_directories(${PROJECT_SOURCE_DIR}/include)

file(GLOB SOURCES 
    "src/*.cpp"
)

list(FILTER SOURCES EXCLUDE REGEX ".*test.*")

add_library(goai SHARED ${SOURCES})

set_target_properties(goai PROPERTIES
    OUTPUT_NAME "goai"
    VERSION ${PROJECT_VERSION}
    SOVERSION 1
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/..
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/..
    ARCHIVE_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/..
)

if(WIN32)
    set_target_properties(goai PROPERTIES
        PREFIX ""
        SUFFIX ".dll"
    )
elseif(APPLE)
    set_target_properties(goai PROPERTIES
        SUFFIX ".dylib"
    )
endif()

include(GNUInstallDirs)

install(TARGETS goai
    EXPORT GoAITargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/goai
    FILES_MATCHING PATTERN "*.h"
)

install(EXPORT GoAITargets
    FILE GoAITargets.cmake
    NAMESPACE GoAI::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/goai
)

if(UNIX)
    configure_file(
        ${PROJECT_SOURCE_DIR}/goai.pc.in
        ${PROJECT_BINARY_DIR}/goai.pc
        @ONLY
    )
    install(FILES ${PROJECT_BINARY_DIR}/goai.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig
    )
endif()

message(STATUS "========================================")
message(STATUS "Go AI Backend Configuration:")
message(STATUS "  Version: ${PROJECT_VERSION}")
message(STATUS "  Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ Compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "  Install Prefix: ${CMAKE_INSTALL_PREFIX}")
message(STATUS "========================================")
