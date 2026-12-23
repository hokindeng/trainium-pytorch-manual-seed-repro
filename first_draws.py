"""The first values of torch.rand on the neuron device barely depend on the seed."""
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
torch.zeros(1, device="neuron").cpu()  # make sure the device is initialized (see script 02)
rows = {"cpu": [], "neuron": []}
for dev in rows:
    for seed in range(8):
        torch.manual_seed(seed)
        rows[dev].append(torch.rand(8, device=dev).cpu())
    print(dev)
    for seed, r in enumerate(rows[dev]):
        print(f"  seed {seed}: " + " ".join(f"{v:.3f}" for v in r.tolist()))
for dev in rows:
    t = torch.stack(rows[dev])
    spread = t.std(dim=0)  # how much each position changes with the seed
    print(f"{dev:7s} std across seeds, per position: " + " ".join(f"{v:.3f}" for v in spread.tolist()))
neuron_spread = torch.stack(rows["neuron"]).std(dim=0)
print("RESULT:", "BUG REPRODUCED (first positions almost constant across seeds)" if float(neuron_spread[:4].max()) < 0.1 else "values vary with the seed (expected)")
