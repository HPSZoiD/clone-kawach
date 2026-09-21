#!/usr/bin/env python3
"""Phase 0 environment verification gate."""
import sys
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import numba
import pydantic
import yaml

def check_cuda():
    if not torch.cuda.is_available():
        print("cuda available: FAIL — no CUDA device")
        return False
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    sm = torch.cuda.get_device_capability(0)
    print(f"cuda available: PASS")
    print(f"gpu: {gpu_name} | sm_{sm[0]}{sm[1]} | {total_mem:.1f} GiB")

    fp16_ok = _matmul_test(device, torch.float16)
    fp32_ok = _matmul_test(device, torch.float32)
    print(f"cuda matmul fp16: {'PASS' if fp16_ok else 'FAIL'}")
    print(f"cuda matmul fp32: {'PASS' if fp32_ok else 'FAIL'}")
    return fp16_ok and fp32_ok

def _matmul_test(device, dtype):
    try:
        a = torch.randn(256, 512, dtype=dtype, device=device)
        b = torch.randn(512, 256, dtype=dtype, device=device)
        c = a @ b
        return c.shape == (256, 256) and c.dtype == dtype
    except Exception as e:
        print(f"  matmul error: {e}")
        return False

def main():
    checks = []

    checks.append(("python", f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"))
    checks.append(("torch", torch.__version__))
    checks.append(("numpy", np.__version__))
    checks.append(("pandas", pd.__version__))
    checks.append(("soundfile", sf.__version__))
    checks.append(("librosa", librosa.__version__))
    checks.append(("numba", numba.__version__))
    checks.append(("pydantic", pydantic.__version__))

    repo_root = Path(__file__).parent.parent
    with open(repo_root / "configs" / "data.yaml") as f:
        cfg = yaml.safe_load(f)
    checks.append(("data.yaml sample_rate", cfg["data"]["sample_rate"]))
    checks.append(("data.yaml max_duration_s", cfg["data"]["max_duration_s"]))

    cuda_ok = check_cuda()

    print("\n--- ENV GATE ---")
    for name, val in checks:
        print(f"  {name}: {val}")

    if cuda_ok:
        print("\nENV GATE: PASS")
        return 0
    else:
        print("\nENV GATE: FAIL")
        return 1

if __name__ == "__main__":
    sys.exit(main())
