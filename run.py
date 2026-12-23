"""A seed set before the neuron device is first used is lost.

Run in a fresh process. With TOUCH_FIRST=1 the device is used once before the first
manual_seed, and the two draws are then equal.
"""
import os

import torch
import torch_neuronx  # noqa: F401

def versions():
    import importlib.metadata as md
    import platform

    found = []
    for n in ("torch", "torch-neuronx", "neuronx-cc"):
        try:
            found.append(f"{n} {md.version(n)}")
        except md.PackageNotFoundError:
            pass
    return ", ".join(found) + f", Python {platform.python_version()}"

print(versions())
if os.environ.get("TOUCH_FIRST"):
    torch.zeros(1, device="neuron").cpu()
torch.manual_seed(0)
a = torch.rand(4, device="neuron").cpu()
torch.manual_seed(0)
b = torch.rand(4, device="neuron").cpu()
print("first  draw after manual_seed(0):", a.tolist())
print("second draw after manual_seed(0):", b.tolist())
print("RESULT:", "same values (expected)" if torch.equal(a, b) else "BUG REPRODUCED (same seed, different values)")
