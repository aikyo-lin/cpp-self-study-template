#!/usr/bin/env python3
"""Build & validate PyTorch C++/CUDA Custom Op: study_accel::fused_rmsnorm."""
import argparse
import os
import pathlib
import torch
from torch.utils.cpp_extension import load


def ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x / rms) * w


def rmsnorm_fake(x, w, eps=1e-5):
    torch._check(x.device == w.device)
    torch._check(x.ndim >= 1 and w.ndim == 1 and x.shape[-1] == w.shape[0])
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def setup_context(ctx, inputs, output):
    x, w, eps = inputs
    ctx.save_for_backward(x, w)
    ctx.eps = eps


def rmsnorm_backward(ctx, grad_out):
    x, w = ctx.saved_tensors
    eps = ctx.eps
    cols = x.shape[-1]
    s = x.pow(2).mean(dim=-1, keepdim=True) + eps
    r = torch.rsqrt(s)
    m = grad_out * w
    dot_mx = (m * x).sum(dim=-1, keepdim=True)
    dx = r * (m - (r.pow(2) / cols) * dot_mx * x)
    reduce_dims = tuple(range(x.ndim - 1))
    dw = (grad_out * r * x).sum(dim=reduce_dims) if reduce_dims else (grad_out * r * x)
    return dx, dw, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()

    root = pathlib.Path(__file__).resolve().parent
    os.environ.setdefault("MAX_JOBS", "2")
    sources = [str(root / "op_study.cpp")]
    if args.cuda:
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
        sources.append(str(root / "op_study_cuda.cu"))

    load(
        name="study_accel_ext_cuda" if args.cuda else "study_accel_ext_cpu",
        sources=sources,
        extra_cflags=["-O2"],
        is_python_module=False,
        verbose=True,
    )

    torch.library.register_fake("study_accel::fused_rmsnorm", rmsnorm_fake)
    torch.library.register_autograd(
        "study_accel::fused_rmsnorm", rmsnorm_backward, setup_context=setup_context
    )

    devices = ["cpu"] + (["cuda"] if args.cuda else [])
    for dev in devices:
        x = torch.randn(4, 16, dtype=torch.double, device=dev, requires_grad=True)
        w = torch.randn(16, dtype=torch.double, device=dev, requires_grad=True)
        out = torch.ops.study_accel.fused_rmsnorm(x, w, 1e-5)
        torch.testing.assert_close(out, ref_rmsnorm(x, w, 1e-5))
        assert torch.autograd.gradcheck(
            torch.ops.study_accel.fused_rmsnorm, (x, w, 1e-5)
        )
        torch.library.opcheck(torch.ops.study_accel.fused_rmsnorm, (x, w, 1e-5))
        print(f"[{dev}] forward, gradcheck, and opcheck PASSED!")


if __name__ == "__main__":
    main()
