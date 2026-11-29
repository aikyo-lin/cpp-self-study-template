#!/usr/bin/env python3
"""Differential C++ -> SystemVerilog (Icarus Verilog) co-verification for INT8 dot4 PE."""
import pathlib
import random
import shutil
import subprocess
import tempfile


def generate_vectors(path: pathlib.Path, count: int = 200, seed: int = 2026) -> None:
    rng = random.Random(seed)
    corners = [
        ([127, 127, 127, 127], [127, 127, 127, 127]),
        ([-128, -128, -128, -128], [-128, -128, -128, -128]),
        ([-128, 127, -128, 127], [127, -128, -128, 127]),
        ([0, 0, 0, 0], [127, -128, 42, -17]),
    ]
    lines = []
    for i in range(count):
        if i < len(corners):
            a, b = corners[i]
        else:
            a = [rng.randint(-128, 127) for _ in range(4)]
            b = [rng.randint(-128, 127) for _ in range(4)]
        acc = sum(x * y for x, y in zip(a, b))
        a_hex = " ".join(f"{x & 0xff:02x}" for x in a)
        b_hex = " ".join(f"{y & 0xff:02x}" for y in b)
        lines.append(f"{a_hex} {b_hex} {acc & 0xffffffff:08x}")
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if not iverilog or not vvp:
        print("iverilog / vvp not found on PATH; skipping RTL co-verification.")
        return 2

    root = pathlib.Path(__file__).resolve().parents[1]
    hw_dir = root / "hw_verilog"
    with tempfile.TemporaryDirectory(prefix="accel-rtl-") as tmp:
        tmp_path = pathlib.Path(tmp)
        vec_file = tmp_path / "dot4_vectors.hex"
        vvp_out = tmp_path / "sim.vvp"
        generate_vectors(vec_file, count=200)

        cmd_compile = [
            iverilog,
            "-g2012",
            "-Wall",
            "-o",
            str(vvp_out),
            str(hw_dir / "pe_mac_array.sv"),
            str(hw_dir / "tb_pe_mac.sv"),
        ]
        subprocess.run(cmd_compile, check=True)
        res = subprocess.run([vvp, str(vvp_out)], cwd=tmp_path, check=True, text=True)
        return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
