#define blk_sz 16

__kernel void matmul(const int N, const int M, const int K,
					 __constant float *a,
					 __constant float *b,
					 __global float *c,
					 __local float *a_wrk,
					 __local float *b_wrk)
{
	const int i = get_global_id(0);
	const int j = get_global_id(1);
	const int i_blk = get_group_id(0);
	const int j_blk = get_group_id(1);
	const int i_loc = get_local_id(0);
	const int j_loc = get_local_id(1);

	const int N_BLK = M / blk_sz;
	int a_base = i_blk * blk_sz * M + i_loc * M + j_loc;
	const int a_inc = blk_sz;
	int b_base = i_loc * K + j_blk * blk_sz + j_loc;
	const int b_inc = blk_sz * K;

	int k_blk, k_loc;
	float res = 0;

	for (k_blk = 0; k_blk < N_BLK; ++k_blk) {
		a_wrk[i_loc * blk_sz + j_loc] = a[a_base];
		b_wrk[i_loc * blk_sz + j_loc] = b[b_base];
		barrier(CLK_LOCAL_MEM_FENCE);

		#pragma unroll
		for (k_loc = 0; k_loc < blk_sz; ++k_loc) {
			res += a_wrk[i_loc * blk_sz + k_loc] * b_wrk[k_loc * blk_sz + j_loc];
		}
		barrier(CLK_LOCAL_MEM_FENCE);

		a_base += a_inc;
		b_base += b_inc;
	}

	c[i * K + j] = res;
}
