#include <ATen/ATen.h>
#include <cuda_runtime.h>
#include <torch/library.h>

namespace {

template <typename scalar_t, int BLOCK_SIZE>
__global__ void rmsnorm_fwd_kernel(const scalar_t *__restrict__ x,
                                   const scalar_t *__restrict__ w,
                                   scalar_t *__restrict__ y, int64_t rows, int64_t cols,
                                   double eps) {
    const int64_t row = blockIdx.x;
    if (row >= rows || cols == 0) return;

    const scalar_t *xr = x + row * cols;
    scalar_t *yr = y + row * cols;

    double sq = 0.0;
    for (int64_t c = threadIdx.x; c < cols; c += BLOCK_SIZE) {
        const double v = static_cast<double>(xr[c]);
        sq += v * v;
    }

    __shared__ double smem[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (BLOCK_SIZE + 31) / 32;

    for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, offset);
    }
    if (lane == 0) smem[warp] = sq;
    __syncthreads();

    if (warp == 0) {
        double total = (lane < num_warps) ? smem[lane] : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, offset);
        }
        if (lane == 0) {
            smem[0] = rsqrt(total / static_cast<double>(cols) + eps);
        }
    }
    __syncthreads();

    const double inv_rms = smem[0];
    for (int64_t c = threadIdx.x; c < cols; c += BLOCK_SIZE) {
        yr[c] = static_cast<scalar_t>(static_cast<double>(xr[c]) * inv_rms *
                                      static_cast<double>(w[c]));
    }
}

at::Tensor fused_rmsnorm_cuda(const at::Tensor &x, const at::Tensor &weight, double eps) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kDouble,
                "float32 or float64 required");
    TORCH_CHECK(x.scalar_type() == weight.scalar_type(), "x and weight dtype must match");
    TORCH_CHECK(x.dim() >= 1 && weight.dim() == 1 && x.size(-1) == weight.size(0),
                "weight must be 1D matching x.size(-1)");
    TORCH_CHECK(eps > 0.0, "eps must be positive");

    auto xc = x.contiguous();
    auto wc = weight.contiguous();
    auto out = at::empty_like(xc);

    const int64_t cols = wc.size(0);
    const int64_t rows = cols > 0 ? (xc.numel() / cols) : 0;
    if (rows == 0) return out;

    AT_DISPATCH_FLOATING_TYPES(xc.scalar_type(), "fused_rmsnorm_cuda", [&] {
        rmsnorm_fwd_kernel<scalar_t, 256><<<static_cast<unsigned int>(rows), 256>>>(
            xc.const_data_ptr<scalar_t>(), wc.const_data_ptr<scalar_t>(),
            out.mutable_data_ptr<scalar_t>(), rows, cols, eps);
    });
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fused_rmsnorm CUDA launch failed");
    return out;
}

} // namespace

TORCH_LIBRARY_IMPL(study_accel, CUDA, m) {
    m.impl("fused_rmsnorm", &fused_rmsnorm_cuda);
}
