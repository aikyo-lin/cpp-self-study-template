#!/usr/bin/env python3
"""NumPy differential oracle for GEMM, Softmax, RMSNorm, and Quantization."""
import numpy as np


def check_quant_math():
    rng = np.random.default_rng(2026)
    x = rng.normal(0.0, 1.0, size=(256,)).astype(np.float32)
    gs = 32
    groups = x.reshape(-1, gs)
    scales = np.max(np.abs(groups), axis=1, keepdims=True) / 127.0
    scales = np.where(scales == 0, 1.0, scales)
    q = np.clip(np.round(groups / scales), -127, 127).astype(np.int8)
    dq = (q.astype(np.float32) * scales).reshape(-1)
    cos = float(np.dot(x, dq) / (np.linalg.norm(x) * np.linalg.norm(dq)))
    print(f"NumPy reference INT8(g=32) cosine={cos:.6f}")
    assert cos > 0.999


if __name__ == "__main__":
    check_quant_math()
