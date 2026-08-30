cmake_minimum_required(VERSION 3.10)

project(st_gpa_link_prediction VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# Default to an optimized build when the caller does not specify one.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

add_executable(app app.cpp)

# OpenMP is optional: the helper builds and runs single-threaded without it (the
# source guards all OpenMP use behind _OPENMP).
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(app PUBLIC OpenMP::OpenMP_CXX)
else()
    message(STATUS "OpenMP not found; building the link-prediction helper single-threaded.")
endif()

# Warning flags differ by compiler family.
if(MSVC)
    target_compile_options(app PRIVATE /W4)
else()
    target_compile_options(app PRIVATE -Wall -Wextra -Wpedantic)
endif()
