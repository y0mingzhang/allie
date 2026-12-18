"""The hand-written kernels, rounds.cu."""

import ctypes
import functools
from pathlib import Path

import torch


@functools.cache
def kernel(name, shared):
    """One that takes so many bytes of shared memory, and the GPU's SMs."""
    lib = Path(torch.__file__).parents[1] / "nvidia/cuda_nvrtc/lib"
    for f in (f"libnvrtc-builtins.so.{torch.version.cuda}", "libnvrtc.so.12"):
        ctypes.CDLL(lib / f, ctypes.RTLD_GLOBAL)
    k = torch.cuda._compile_kernel(Path(__file__).with_name("rounds.cu").read_text(), name)
    k.set_shared_memory_config(shared)
    return k, torch.cuda.get_device_properties().multi_processor_count
