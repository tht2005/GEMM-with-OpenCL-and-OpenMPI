#include <iostream>
#include <chrono>
#include <random>
#include <cassert>

#include <mpi.h>
#include <CL/opencl.hpp>

#include "kernel_source.hpp"

void matmul(const int N, const int M, const int K, const int blk_sz,
			float *a, float *b, float *c)
{
	try {
		cl::Context context(CL_DEVICE_TYPE_GPU);
		cl::Device device = context.getInfo<CL_CONTEXT_DEVICES>()[0];
		cl::CommandQueue queue(context, device);
		cl::Program program(context, MATMUL_SOURCE);
		try {
			program.build();
		} catch(cl::Error &e) {
            cl::Device device = context.getInfo<CL_CONTEXT_DEVICES>()[0];
            std::cerr << "Build Log:\n" << program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device) << std::endl;
            throw e;			
		}
		cl::Kernel kernel(program, "matmul");

		cl::Buffer bufA(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * N * M, a);
		cl::Buffer bufB(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * M * K, b);
		cl::Buffer bufC(context, CL_MEM_WRITE_ONLY, sizeof(float) * N * K, NULL);

		kernel.setArg(0, N);
		kernel.setArg(1, M);
		kernel.setArg(2, K);
		kernel.setArg(3, bufA);
		kernel.setArg(4, bufB);
		kernel.setArg(5, bufC);
		kernel.setArg(6, cl::Local(sizeof(float) * blk_sz * blk_sz));
		kernel.setArg(7, cl::Local(sizeof(float) * blk_sz * blk_sz));

		queue.enqueueNDRangeKernel(kernel, cl::NullRange, cl::NDRange(N, K), cl::NDRange(blk_sz, blk_sz));
		queue.finish();
		queue.enqueueReadBuffer(bufC, true, 0, sizeof(float) * N * K, (void *)c);

	} catch(cl::Error& e) {
		std::cout << e.what() << std::endl;
		throw e;
	}
}

void bruteforce_matmul(const int N, const int M, const int K,
					   float *a, float *b, float *c)
{
	float res;
	for (int i = 0; i < N; ++i) {
		for (int j = 0; j < K; ++j) {
			res = 0;
			for (int k = 0; k < M; ++k) {
				res += a[i * M + k] * b[k * K + j];
			}
			c[i * K + j] = res;
		}
	}
}

std::mt19937 rng(std::chrono::steady_clock::now().time_since_epoch().count());

void generate_matrix(float *a, int nrow, int ncol)
{
	for (int i = 0; i < nrow * ncol; ++i) {
		unsigned t = (unsigned)rng() % 500;
		a[i] = (float)t / 500.;
	}
}

void element_dist(int sendcounts[], int displs[], int nrow, int ncol, int world_size)
{
	int pls = 0;
	int _div = nrow / world_size * ncol;
	for (int i = 0; i < world_size; ++i) {
		displs[i] = pls;
		pls += _div;
		sendcounts[i] = _div;
	}
	sendcounts[world_size - 1] += nrow % world_size * ncol;
}

int main(int argc, char *argv[])
{
	MPI_Init(NULL, NULL);
	int world_size;
	MPI_Comm_size(MPI_COMM_WORLD, &world_size);
	int world_rank;
	MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

	const int N = 1 << 10, M = 1 << 11, K = 1 << 9;
	const int blk_sz = 16; // NOTE: must be equal to #define blk_sz in matmul.cl
	const float EPS = 1e-3;
	
	int sendcounts[world_size];
	int displs[world_size];
	element_dist(sendcounts, displs, N, M, world_size);

	const int N_local = sendcounts[world_rank] / M;
	
	assert(N_local % blk_sz == 0);

   	float *a_root = NULL;
	float *a = new float[sendcounts[world_rank]];
	float *b = new float[M * K];
	float *c = new float[N_local * K];
	float *c_root = NULL;

	if (world_rank == 0) {
		a_root = new float[N * M];
		c_root = new float[N * K];
		generate_matrix(a_root, N, M);
		generate_matrix(b, M, K);
	}

	std::chrono::time_point<std::chrono::steady_clock> begin, end;

	if (world_rank == 0) begin = std::chrono::steady_clock::now();
	MPI_Scatterv((void *)a_root, sendcounts, displs, MPI_FLOAT, (void *)a, sendcounts[world_rank],
				 MPI_FLOAT, 0, MPI_COMM_WORLD);
	MPI_Bcast((void *)b, M * K, MPI_FLOAT, 0, MPI_COMM_WORLD);
	matmul(N_local, M, K, blk_sz, a, b, c);
	int recvcounts[world_size];
	for (int i = 0, t = 0; i < world_size; ++i) {
		recvcounts[i] = sendcounts[i] / M * K;
		displs[i] = t;
		t += recvcounts[i];
	}
	MPI_Gatherv(c, N_local * K, MPI_FLOAT, c_root, recvcounts, displs,
				MPI_FLOAT, 0, MPI_COMM_WORLD);
	if (world_rank == 0) {
		end = std::chrono::steady_clock::now();
		std::cout << "MPI + OpenCL runtime: "
				  << std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count() << "ms" << std::endl;		
	}

	if (world_rank == 0) {
		begin = std::chrono::steady_clock::now();
		float *c_brute = new float[N * K];
		bruteforce_matmul(N, M, K, a_root, b, c_brute);
		for (int i = 0; i < N * K; ++i) {
			if (abs(c_root[i] - c_brute[i]) >= EPS) {
				std::cerr << "Error >= " << EPS << std::endl;
				MPI_Abort(MPI_COMM_WORLD, 1);
			}
		}
		end = std::chrono::steady_clock::now();
		std::cout << "Brute force O(n^3) runtime: "
				  << std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count() << "ms" << std::endl;		
		delete[] c_brute;

		begin = std::chrono::steady_clock::now();		
		matmul(N, M, K, blk_sz, a_root, b, c_root);
		end = std::chrono::steady_clock::now();
		std::cout << "OpenCL runtime: "
				  << std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count() << "ms" << std::endl;		
	}

	delete[] a;
	delete[] b;
	delete[] c;
	if (a_root) delete[] a_root;
	if (c_root) delete[] c_root;

	MPI_Finalize();
	return 0;
}
