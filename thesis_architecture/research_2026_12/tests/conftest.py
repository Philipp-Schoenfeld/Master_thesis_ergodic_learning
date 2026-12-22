"""Shared test setup: import path, and a workaround for native crashes of CPU-only runs on Windows.

With CUDA_VISIBLE_DEVICES=-1, torch.cuda.is_available() still initialises the NVIDIA driver, which loads
and unloads nvdxgdmal64.dll. A leftover driver thread can later jump into the unloaded DLL (exit code
-1073741819, reported in whatever Python code happens to run). The NVML-based check skips that
initialisation. It must be set before torch checks for CUDA; the same variable helps CPU-only scripts
that never call backward(). It is not sufficient for longer CPU runs with gradients: they still crashed in
the autograd engine with the GPU masked. Start those without CUDA_VISIBLE_DEVICES=-1 and use device='cpu'.
"""
import os
import pathlib
import sys

if os.environ.get('CUDA_VISIBLE_DEVICES') == '-1':
    os.environ.setdefault('PYTORCH_NVML_BASED_CUDA_CHECK', '1')

_ROOT = str(pathlib.Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
