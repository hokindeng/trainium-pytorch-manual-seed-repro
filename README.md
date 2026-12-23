# Seed set before the first device use is lost; first draws after manual_seed barely depend on the seed

**Area:** random numbers · **Status:** reproduces on torch-neuronx 2.14.3.1 with neuronx-cc 2.29 (December 2026) · **Run time:** under a minute

Two observations about `torch.manual_seed` and the device generator.

**1. A seed set before the device is first used is lost.** In a fresh process, `torch.manual_seed(0)` followed by the first use of the device does not seed the device generator: two draws after two identical `manual_seed(0)` calls differ. Once the device has been used before the first `manual_seed` (`TOUCH_FIRST=1` in the script), they are equal.

**2. The first values after `manual_seed(s)` hardly depend on `s`.** The first three values of `torch.rand(8, device="neuron")` are close to 0.043, 0.086, 0.130 (multiples of 0.0432) for every seed tried; the standard deviation across seeds is 0.000 for the first three positions, against about 0.25 to 0.35 on CPU. Later positions vary normally. Anything that samples a small tensor right after seeding (a random mask, a permutation, a dropout mask in a short test) gets nearly the same values regardless of the seed.

Our workaround is to draw on CPU with a CPU generator and move the result to the device, and to seed again after the model is on the device.

## Expected

`manual_seed` before the first device use seeds the device generator, and the first draws after seeding differ between seeds as they do on CPU.

## Why it matters

A run seeded before the model is moved to the device is not reproducible, and small random tensors drawn right after seeding (masks, permutations, dropout in short tests) are nearly identical for every seed.

## Run

Needs a Trainium instance with the Neuron PyTorch packages (we used the DLAMI environment `aws_neuronx_venv_torch_neuronx_2_14_3_1`); uses one NeuronCore. No dataset and no library other than `torch` and `torch-neuronx`.

```bash
python run.py
TOUCH_FIRST=1 python run.py
python first_draws.py
```

Every run ends with a `RESULT:` line. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (two draws after two identical `manual_seed(0)` calls in a fresh process); `first_draws.py` (the first eight values after `manual_seed(s)` for several seeds, device and CPU).

## Output on trn2

```
$ python run.py
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
first  draw after manual_seed(0): [0.42984092235565186, 0.8831367492675781, 0.7498031854629517, 0.7162476778030396]
second draw after manual_seed(0): [0.04320788383483887, 0.08644235134124756, 0.13013839721679688, 0.18063604831695557]
RESULT: BUG REPRODUCED (same seed, different values)

$ TOUCH_FIRST=1 python run.py
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
first  draw after manual_seed(0): [0.04320788383483887, 0.08644235134124756, 0.13013839721679688, 0.18063604831695557]
second draw after manual_seed(0): [0.04320788383483887, 0.08644235134124756, 0.13013839721679688, 0.18063604831695557]
RESULT: same values (expected)
```

```
$ python first_draws.py
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
cpu
  seed 0: 0.496 0.768 0.088 0.132 0.307 0.634 0.490 0.896
  seed 1: 0.758 0.279 0.403 0.735 0.029 0.800 0.397 0.754
  seed 2: 0.615 0.381 0.637 0.474 0.714 0.619 0.443 0.096
  seed 3: 0.004 0.106 0.286 0.027 0.472 0.060 0.772 0.744
  seed 4: 0.560 0.559 0.091 0.210 0.007 0.039 0.993 0.913
  seed 5: 0.830 0.126 0.907 0.820 0.920 0.117 0.164 0.738
  seed 6: 0.572 0.554 0.987 0.608 0.235 0.449 0.674 0.748
  seed 7: 0.535 0.199 0.659 0.657 0.233 0.425 0.207 0.630
neuron
  seed 0: 0.043 0.086 0.130 0.181 0.349 0.267 0.436 0.346
  seed 1: 0.043 0.086 0.130 0.174 0.239 0.658 0.326 0.746
  seed 2: 0.043 0.086 0.130 0.176 0.263 0.056 0.350 0.146
  seed 3: 0.043 0.086 0.130 0.175 0.255 0.923 0.342 0.012
  seed 4: 0.043 0.086 0.130 0.181 0.333 0.251 0.420 0.345
  seed 5: 0.043 0.086 0.130 0.179 0.310 0.853 0.397 0.946
  seed 6: 0.043 0.086 0.130 0.178 0.286 0.455 0.373 0.545
  seed 7: 0.043 0.086 0.130 0.178 0.294 0.587 0.381 0.679
cpu     std across seeds, per position: 0.247 0.238 0.346 0.298 0.321 0.291 0.282 0.257
neuron  std across seeds, per position: 0.000 0.000 0.000 0.002 0.038 0.305 0.038 0.316
RESULT: BUG REPRODUCED (first positions almost constant across seeds)
```

Same text as a file: [`results/trn2_output.txt`](results/trn2_output.txt).

## Environment

```
torch-neuronx             : 2.14.3.1.5+b3b0a82
torch                     : 2.14.0+cpu
neuronx-cc                : 2.29.40821.0+49bd17bc
nki                       : 0.8.1+48175565016.gc1567cff
Neuron driver             : 2.32.27.0
aws-neuronx-runtime-lib   : 2.36.47.0-16ab5d80c
aws-neuronx-collectives   : 2.36.15.0-8875d385c
aws-neuronx-tools         : 2.34.58.0-e55ceef94
instance type             : trn2.48xlarge
logical NeuronCore config : 2
device usable from torch  : yes
OS                        : Linux-7.0.0-1021-aws-x86_64-with-glibc2.39
Python                    : 3.12.3
```

(`python -m torch_neuronx.collect_env`, Neuron DLAMI venv `aws_neuronx_venv_torch_neuronx_2_14_3_1`.)

## Context

Found while adding Trainium support (native PyTorch backend) to [stable-pretraining](https://github.com/galilai-group/stable-pretraining), a self-supervised learning library, by comparing every method with CPU on identical weights, inputs and random draws. Reported to the AWS Neuron team as [aws-neuron/torch-neuronx#1074](https://github.com/aws-neuron/torch-neuronx/issues/1074).

Author: Hokin Deng · License: Apache-2.0
