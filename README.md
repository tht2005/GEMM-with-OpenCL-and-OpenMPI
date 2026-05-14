# Distributed GPU Matrix Multiplication (MPI + OpenCL)

A high-performance computing (HPC) pipeline that computes the matrix product $C = A \times B$ by combining distributed memory parallelism (MPI) with hardware acceleration (OpenCL). 

This project demonstrates how to partition large mathematical workloads across multiple cluster nodes, accelerate the local computation using GPU shared-memory tiling, and gather the results back to a root node for validation.

## Prerequisites

To build and run this project, you will need:

* **C++ Compiler:** Supporting C++11 or higher (e.g., GCC, Clang).
* **MPI Implementation:** OpenMPI or MPICH installed and configured.
* **OpenCL:** OpenCL headers (`<CL/opencl.hpp>`) and a valid OpenCL Installable Client Driver (ICD) for your GPU (NVIDIA, AMD, or Intel).
* **CMake:** Version 3.10 or higher.

## Building the Project

This project uses CMake for its build system. Run the following commands in the root directory of the project:

```bash
# Create a build directory
mkdir build
cd build

# Configure the project
cmake ..

# Compile the code
make