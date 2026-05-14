cmake_minimum_required(VERSION 3.15)
project(hypT VERSION 1.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MPI REQUIRED)
find_package(OpenCL REQUIRED)

include_directories(include)
include_directories(${MPI_CXX_INCLUDE_DIRS})
include_directories(${OpenCL_INCLUDE_DIRS})

add_executable(main main.cpp)
target_link_libraries(main PRIVATE
  MPI::MPI_CXX
  OpenCL::OpenCL
)
add_compile_definitions(CL_HPP_ENABLE_EXCEPTIONS)
add_compile_definitions(CL_HPP_TARGET_OPENCL_VERSION=200)

file(READ matmul.cl MATMUL_SOURCE)
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/kernel_source.hpp.in" "${CMAKE_CURRENT_SOURCE_DIR}/kernel_source.hpp" @ONLY)
