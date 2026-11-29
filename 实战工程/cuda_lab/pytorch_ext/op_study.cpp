#include <ATen/ATen.h>
#include <torch/library.h>
#include <cmath>

namespace {

at::Tensor fused_rmsnorm_cpu(const at::Tensor &x, const at::Tensor &weight, double eps) {
    TORCH_CHECK(x.device().is_cpu() && weight.device().is_cpu(), "CPU tensors required");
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

    AT_DISPATCH_FLOATING_TYPES(xc.scalar_type(), "fused_rmsnorm_cpu", [&] {
        const scalar_t *xp = xc.const_data_ptr<scalar_t>();
        const scalar_t *wp = wc.const_data_ptr<scalar_t>();
        scalar_t *yp = out.mutable_data_ptr<scalar_t>();
        for (int64_t r = 0; r < rows; ++r) {
            const scalar_t *xr = xp + r * cols;
            scalar_t *yr = yp + r * cols;
            double sq = 0.0;
            for (int64_t c = 0; c < cols; ++c) {
                const double v = static_cast<double>(xr[c]);
                sq += v * v;
            }
            const double inv_rms = 1.0 / std::sqrt(sq / static_cast<double>(cols) + eps);
            for (int64_t c = 0; c < cols; ++c) {
                yr[c] = static_cast<scalar_t>(static_cast<double>(xr[c]) * inv_rms *
                                              static_cast<double>(wp[c]));
            }
        }
    });
    return out;
}

} // namespace

TORCH_LIBRARY(study_accel, m) {
    m.def("fused_rmsnorm(Tensor x, Tensor weight, float eps=1e-5) -> Tensor");
}

TORCH_LIBRARY_IMPL(study_accel, CPU, m) {
    m.impl("fused_rmsnorm", &fused_rmsnorm_cpu);
}
